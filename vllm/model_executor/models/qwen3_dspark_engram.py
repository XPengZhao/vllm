# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SpecForge's causal n-gram pattern memory for sequential DSpark sampling."""

from itertools import accumulate

import torch
from torch import nn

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
        self.vector_gate = options.get("vector_gate", False)
        if type(self.vector_gate) is not bool:
            raise ValueError("Engram vector_gate must be a boolean")
        self.signed_sqrt_gate = options.get("signed_sqrt_gate", False)
        if type(self.signed_sqrt_gate) is not bool:
            raise ValueError("Engram signed_sqrt_gate must be a boolean")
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
        self.table = nn.Embedding(sum(self.counts), dim)
        self.register_buffer("moduli", torch.tensor(self.counts), persistent=False)
        self.register_buffer(
            "offsets",
            torch.tensor([0, *accumulate(self.counts[:-1])]),
            persistent=False,
        )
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

    def correction(self, query, older, previous, current, modulation=None):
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
        memory = memory.flatten(1)
        key = self.key_norm(self.key(memory))
        score = (query.float() * key.float()).sum(-1, keepdim=True) * self.scale
        if self.signed_sqrt_gate:
            score = score.abs().clamp_min(1e-6).sqrt() * score.sign()
        gate = score.sigmoid()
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
