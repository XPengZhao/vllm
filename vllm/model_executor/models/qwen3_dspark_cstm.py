# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CSTM sparse transition memory for sequential DSpark sampling.

Mirrors ``specforge.modeling.draft.markov_cstm.CSTM``: an exact radix-key
n-gram table (``exact_radix_v1`` — no hash collisions) holding, per entry,
``K`` candidate token ids, a static logit bias per candidate, and a
per-candidate key vector for context-dependent scoring. Corrections are
scattered onto the K candidate logits only; every other logit passes
through unchanged.
"""

import math

import torch
from torch import nn


class DSparkCSTMMemory(nn.Module):
    """Serving twin of the training-side CSTM transition memory."""

    def __init__(self, config, options) -> None:
        super().__init__()
        if options.get("lookup_version") != "exact_radix_v1":
            raise ValueError("Unsupported CSTM lookup version")
        self.vocab_size = config.vocab_size
        if self.vocab_size**3 >= 2**63:
            raise ValueError("CSTM trigram keys exceed signed int64")
        self.counts = tuple(options["entry_counts"])
        self.k = options["candidate_count"]
        self.rank = options["query_rank"]
        if (
            len(self.counts) != 2
            or any(type(n) is not int or n < 0 for n in self.counts)
            or type(self.k) is not int
            or self.k < 1
            or type(self.rank) is not int
            or self.rank < 1
        ):
            raise ValueError("Invalid CSTM dimensions")
        rows = 1 + sum(self.counts)
        # Row zero is the miss sentinel. These persistent buffers travel in
        # the checkpoint weights and are copied explicitly in load_weights.
        self.register_buffer("keys2", torch.zeros(self.counts[0], dtype=torch.int64))
        self.register_buffer("keys3", torch.zeros(self.counts[1], dtype=torch.int64))
        self.register_buffer(
            "token_ids", torch.full((rows, self.k), -1, dtype=torch.int32)
        )
        self.bias = nn.Embedding(rows, self.k, padding_idx=0)
        self.weights = nn.Embedding(rows, self.k * self.rank, padding_idx=0)
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.query = nn.Linear(config.hidden_size, self.rank, bias=False)
        self.scale = 1 / math.sqrt(self.rank)

    def project_query(self, hidden: torch.Tensor) -> torch.Tensor:
        """Per-position context query ([.., hidden] -> [.., rank]).

        Precomputable for every draft position in the parallel phase so the
        sequential critical path only performs lookup -> dot -> scatter.
        """
        return self.query(self.norm(hidden))

    def lookup_entry(
        self, older: torch.Tensor, previous: torch.Tensor, current: torch.Tensor
    ) -> torch.Tensor:
        """Entry row for the history ending at ``current``, inclusive.

        Rows: 0 = miss sentinel; 1..counts[0] = bigram (previous, current);
        1+counts[0].. = trigram (older, previous, current). Mirrors the
        training ``bucket_ids`` exactly, including the availability guards.
        """
        current = current.long()
        previous = previous.long()
        older = older.long()
        key2 = previous * self.vocab_size + current
        key3 = older * self.vocab_size**2 + key2
        entries = torch.zeros_like(key2)
        offset = 1
        for keys, key, available in (
            (self.keys2, key2, previous >= 0),
            (self.keys3, key3, older >= 0),
        ):
            if keys.numel():
                index = torch.searchsorted(keys, key.contiguous())
                safe = index.clamp_max(keys.numel() - 1)
                hit = available & (index < keys.numel()) & (keys[safe] == key)
                entries = torch.where(hit, index + offset, entries)
            offset += keys.numel()
        return entries

    def correct(
        self,
        entries: torch.Tensor,
        q: torch.Tensor,
        logits: torch.Tensor,
    ) -> torch.Tensor:
        """Scatter the entry's candidate logit corrections onto ``logits``.

        ``q`` is the already-projected context query ([.., rank]); invalid
        candidates (miss sentinel or padding) contribute exactly zero.
        """
        ids = self.token_ids[entries]
        valid = (entries[..., None] > 0) & (ids >= 0)
        matrix = self.weights(entries).reshape(*entries.shape, self.k, self.rank)
        scores = (
            self.bias(entries)
            + (matrix.float() * q.float().unsqueeze(-2)).sum(-1) * self.scale
        )
        scores = scores.masked_fill(~valid, 0).to(logits.dtype)
        return logits.scatter_add(-1, ids.clamp_min(0).long(), scores)


def cstm_history(
    all_token_ids: torch.Tensor,
    request_rows: torch.Tensor,
    anchor_positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The two committed predecessors of the anchor token; -1 disables.

    Same indexing convention as the Engram history helper so both memories
    read the committed sequence identically.
    """
    rows = request_rows.long().clamp_min(0)

    def token_at(offset):
        pos = anchor_positions - offset
        ids = all_token_ids[rows, pos.clamp(0, all_token_ids.shape[1] - 1)]
        return torch.where((request_rows >= 0) & (pos >= 0), ids, -1).long()

    return token_at(2), token_at(1)
