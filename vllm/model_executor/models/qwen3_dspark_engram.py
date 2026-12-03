# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SpecForge's causal n-gram pattern memory for sequential DSpark sampling."""

from itertools import accumulate

import torch
from torch import nn
from torch.nn import functional as F

# Key pattern per hash head, mirroring SpecForge's markov_engram._PATTERN_OFFSETS:
# offsets count back from the candidate token (0 = candidate, 1/2 = history);
# position k is hashed with multipliers[k] and a head's key is the XOR of its
# pattern's position products.
_PATTERN_OFFSETS = {
    "t-2": (2,),
    "t-1": (1,),
    "t-2|t": (2, 0),
    "t-2|t-1": (2, 1),
    "t-1|t": (1, 0),
    "t-2|t-1|t": (2, 1, 0),
}


class DSparkEngramMemory(nn.Module):
    def __init__(self, config, options):
        super().__init__()
        if options["hash_version"] != "xor_v1":
            raise ValueError("Unsupported Markov Engram hash version")
        self.readout = options.get("readout", "gated")
        if self.readout not in ("gated", "candidate"):
            raise ValueError("Engram readout must be gated or candidate")
        self.is_candidate = self.readout == "candidate"
        candidate = options.get("candidate_scorer", {})
        if not isinstance(candidate, dict):
            raise ValueError("Engram candidate_scorer must be an object")
        if not self.is_candidate and candidate:
            raise ValueError("candidate_scorer requires readout=candidate")
        self.use_memory = candidate.get("use_memory", True)
        if type(self.use_memory) is not bool:
            raise ValueError("candidate_scorer.use_memory must be a boolean")
        self.vector_gate = options.get("vector_gate", False)
        if type(self.vector_gate) is not bool:
            raise ValueError("Engram vector_gate must be a boolean")
        heads = options.get("heads_per_order", 2)
        patterns = options.get("head_patterns")
        if patterns is None:
            # Legacy layout: heads_per_order bigram heads, then trigram heads.
            if type(heads) is not int or heads <= 0:
                raise ValueError("Invalid Markov Engram table or hash configuration")
            patterns = ["t-1|t"] * heads + ["t-2|t-1|t"] * heads
        if (
            not isinstance(patterns, (list, tuple))
            or not patterns
            or any(p not in _PATTERN_OFFSETS for p in patterns)
        ):
            raise ValueError("Invalid Markov Engram head patterns")
        self.patterns = tuple(_PATTERN_OFFSETS[p] for p in patterns)
        self.counts = tuple(options["bucket_counts"])
        self.multipliers = tuple(options["hash_multipliers"])
        dim = options["head_dim"]
        if (
            len(self.counts) != len(self.patterns)
            or any(type(n) is not int or n < 2 for n in self.counts)
            or len(set(self.counts)) != len(self.counts)
            or type(dim) is not int
            or dim <= 0
            or len(self.multipliers) != 3
            or any(type(n) is not int or n <= 0 or n % 2 == 0 for n in self.multipliers)
        ):
            raise ValueError("Invalid Markov Engram table or hash configuration")
        width = len(self.counts) * dim
        self.table = nn.Embedding(sum(self.counts), dim) if self.use_memory else None
        self.register_buffer("moduli", torch.tensor(self.counts), persistent=False)
        self.register_buffer(
            "offsets",
            torch.tensor([0, *accumulate(self.counts[:-1])]),
            persistent=False,
        )
        if self.is_candidate:
            if self.vector_gate:
                raise ValueError("candidate readout replaces vector_gate")
            self.candidate_count = candidate.get("candidate_count", 32)
            projection_dim = candidate.get("projection_dim", 128)
            hidden_dim = candidate.get("hidden_dim", 128)
            for name, value in (
                ("candidate_count", self.candidate_count),
                ("projection_dim", projection_dim),
                ("hidden_dim", hidden_dim),
                ("chunk_size", candidate.get("chunk_size", 64)),
            ):
                if type(value) is not int or value <= 0:
                    raise ValueError(
                        f"candidate_scorer.{name} must be a positive integer"
                    )
            vocab_size = getattr(config, "draft_vocab_size", None) or config.vocab_size
            if self.candidate_count > vocab_size:
                raise ValueError("candidate_count cannot exceed vocabulary size")
            self.hidden_proj = nn.Linear(config.hidden_size, projection_dim, bias=False)
            self.previous_proj = nn.Linear(
                config.hidden_size, projection_dim, bias=False
            )
            self.candidate_proj = nn.Linear(
                config.hidden_size, projection_dim, bias=False
            )
            self.memory_proj = (
                nn.Linear(width, projection_dim, bias=False)
                if self.use_memory
                else None
            )
            self.scorer_in = nn.Linear(4 * projection_dim, hidden_dim)
            self.scorer_out = nn.Linear(hidden_dim, 1)
            return
        self.query = nn.Linear(config.hidden_size, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, config.markov_rank, bias=False)
        self.query_norm = nn.RMSNorm(width, eps=config.rms_norm_eps)
        self.key_norm = nn.RMSNorm(width, eps=config.rms_norm_eps)
        self.scale = width**-0.5
        if self.vector_gate:
            self.vector_gate_norm = nn.RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            self.vector_gate_proj = nn.Linear(config.hidden_size, config.markov_rank)

    def modulation(self, hidden_states):
        if not self.vector_gate:
            return None
        return (
            2.0
            * self.vector_gate_proj(self.vector_gate_norm(hidden_states))
            .float()
            .sigmoid()
        )

    def pack_weights(self, weights, prefix):
        if self.use_memory:
            assert self.table is not None
            rows = []
            for idx, count in enumerate(self.counts):
                name = f"{prefix}tables.{idx}.weight"
                row = weights.pop(name, None)
                if row is None or row.shape != (count, self.table.embedding_dim):
                    raise ValueError(f"Missing or incompatible Engram table: {name}")
                rows.append(row)
            weights[prefix + "table.weight"] = torch.cat(rows)
        for name, parameter in self.named_parameters():
            if prefix + name not in weights:
                raise ValueError(f"Missing Engram weight: {prefix}{name}")
            if weights[prefix + name].shape != parameter.shape:
                raise ValueError(f"Incompatible Engram weight: {prefix}{name}")

    def lookup(self, older, previous, current):
        assert self.table is not None
        histories = (current.long(), previous, older)  # t, t-1, t-2
        products = tuple(
            histories[offset] * self.multipliers[offset] for offset in range(3)
        )
        hashes, valids = [], []
        for offsets in self.patterns:
            # Candidate validity mirrors SpecForge's bucket_ids: required for
            # every head, then combined with the pattern's history positions.
            mixed, valid = 0, histories[0] >= 0
            for offset in offsets:
                mixed = mixed ^ products[offset]
                if offset:
                    valid = valid & (histories[offset] >= 0)
            hashes.append(mixed)
            valids.append(valid)
        ids = torch.stack(hashes, dim=-1).remainder(self.moduli) + self.offsets
        memory = self.table(ids)
        memory = memory * torch.stack(valids, dim=-1).unsqueeze(-1)
        return memory.flatten(1)

    def correct_logits(self, logits, hidden, older, previous, current, embedding):
        """Score baseline Top-K tokens; keep full-vocabulary normalization."""
        candidates = logits.topk(self.candidate_count, dim=-1).indices
        # Use the target's actual embedding module (including TP collectives).
        # Draft input embedding may contain a separate learned mask row.
        tokens = torch.cat((current.long()[:, None], candidates), dim=-1)
        embedded = (
            embedding(tokens.flatten())
            .reshape(tokens.shape[0], tokens.shape[1], -1)
            .to(hidden.dtype)
        )
        h = self.hidden_proj(hidden)
        t = self.previous_proj(embedded[:, 0])
        v = self.candidate_proj(embedded[:, 1:])
        if self.use_memory:
            assert self.memory_proj is not None
            m = self.memory_proj(self.lookup(older, previous, current))
        else:
            m = torch.zeros_like(h)
        count = self.candidate_count
        features = torch.cat(
            [
                h[:, None].expand(-1, count, -1),
                t[:, None].expand(-1, count, -1),
                v,
                m[:, None].expand(-1, count, -1),
            ],
            dim=-1,
        )
        scores = self.scorer_out(F.silu(self.scorer_in(features))).squeeze(-1)
        return logits.scatter_add(-1, candidates, scores.to(logits.dtype))

    def correction(self, query, older, previous, current, modulation=None):
        memory = self.lookup(older, previous, current)
        key = self.key_norm(self.key(memory))
        gate = (
            (query.float() * key.float()).sum(-1, keepdim=True) * self.scale
        ).sigmoid()
        value = self.value(memory)
        if self.vector_gate:
            if modulation is None:
                raise ValueError("Vector-gated Engram requires hidden-state modulation")
            value = modulation.to(value.dtype) * value
        return gate.to(value.dtype) * value


def engram_history(all_token_ids, request_rows, anchor_positions):
    """Take only the two committed predecessors; -1 disables missing orders."""
    rows = request_rows.long().clamp_min(0)

    def token_at(offset):
        pos = anchor_positions - offset
        ids = all_token_ids[rows, pos.clamp(0, all_token_ids.shape[1] - 1)]
        return torch.where((request_rows >= 0) & (pos >= 0), ids, -1).long()

    return token_at(2), token_at(1)
