# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for the CSTM sparse transition memory: exact radix lookup,
entry offsets, the miss sentinel, and the scatter-add correction."""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.models.qwen3_dspark_cstm import DSparkCSTMMemory

VOCAB = 10


def _memory():
    config = SimpleNamespace(vocab_size=VOCAB, hidden_size=6, rms_norm_eps=1e-6)
    options = {
        "lookup_version": "exact_radix_v1",
        "entry_counts": [3, 4],
        "candidate_count": 2,
        "query_rank": 2,
    }
    torch.manual_seed(0)
    memory = DSparkCSTMMemory(config, options)
    memory.keys2.copy_(torch.tensor([12, 45, 78], dtype=torch.int64))
    memory.keys3.copy_(torch.tensor([123, 456, 789, 999], dtype=torch.int64))
    memory.token_ids.copy_(torch.full((8, 2), -1, dtype=torch.int32))
    memory.token_ids[1] = torch.tensor([5, 6])
    memory.token_ids[2] = torch.tensor([7, 8])
    memory.token_ids[4] = torch.tensor([1, 2])
    memory.token_ids[5] = torch.tensor([3, 4])
    return memory


def test_lookup_entry_hits_bigram_row():
    memory = _memory()
    entries = memory.lookup_entry(
        older=torch.zeros(1, dtype=torch.long),
        previous=torch.tensor([1]),
        current=torch.tensor([2]),
    )
    assert entries.tolist() == [1]


def test_lookup_entry_hits_trigram_row_with_offset():
    memory = _memory()
    entries = memory.lookup_entry(
        older=torch.tensor([1]),
        previous=torch.tensor([2]),
        current=torch.tensor([3]),
    )
    assert entries.tolist() == [4]


def test_lookup_entry_miss_returns_sentinel():
    memory = _memory()
    entries = memory.lookup_entry(
        older=torch.tensor([5]),
        previous=torch.tensor([9]),
        current=torch.tensor([9]),
    )
    assert entries.tolist() == [0]


def test_lookup_entry_unavailable_history_returns_sentinel():
    memory = _memory()
    entries = memory.lookup_entry(
        older=torch.tensor([-1]),
        previous=torch.tensor([-1]),
        current=torch.tensor([2]),
    )
    assert entries.tolist() == [0]


def test_correct_scatters_only_candidate_logits():
    memory = _memory()
    memory.bias.weight.data.zero_()
    memory.weights.weight.data.zero_()
    memory.bias.weight.data[1] = torch.tensor([0.5, -0.5])
    memory.weights.weight.data[1, 0] = 1.0
    memory.weights.weight.data[1, 3] = -1.0
    memory.query.weight.data.copy_(torch.tensor([[2.0, 0.0], [0.0, 1.0]]))

    entries = torch.tensor([1])
    hidden = torch.tensor([[3.0, -2.0, 1.0, 4.0, 0.5, 2.0]])
    q = memory.query(memory.norm(hidden))
    scores = (
        memory.bias.weight.data[1]
        + (memory.weights.weight.data[1].view(2, 2).float() * q.float()).sum(-1)
        * memory.scale
    )
    logits = torch.zeros(1, VOCAB)
    out = memory.correct(entries, q, logits)
    assert out[0, 5].item() == scores[0, 0].item()
    assert out[0, 6].item() == scores[0, 1].item()
    mask = torch.zeros(VOCAB, dtype=torch.bool)
    mask[[5, 6]] = True
    assert torch.equal(out[0, ~mask], torch.zeros(VOCAB - 2))


def test_correct_miss_row_and_padding_contribute_zero():
    memory = _memory()
    torch.manual_seed(2)
    logits = torch.randn(1, VOCAB)
    reference = logits.clone()
    out = memory.correct(torch.zeros(1, dtype=torch.long), torch.randn(1, 2), logits)
    torch.testing.assert_close(out, reference)
    memory.token_ids[1] = torch.tensor([-1, 6])
    logits2 = torch.randn(1, VOCAB)
    reference2 = logits2.clone()
    out2 = memory.correct(torch.ones(1, dtype=torch.long), torch.randn(1, 2), logits2)
    torch.testing.assert_close(out2[0, 6], reference2[0, 6] + 0.0, atol=0, rtol=0)
    torch.testing.assert_close(out2[0, 0], reference2[0, 0], atol=0, rtol=0)


def test_rejects_bad_configuration():
    config = SimpleNamespace(vocab_size=VOCAB, hidden_size=6, rms_norm_eps=1e-6)
    with pytest.raises(ValueError, match="lookup version"):
        DSparkCSTMMemory(
            config,
            {
                "lookup_version": "hash_v2",
                "entry_counts": [3, 4],
                "candidate_count": 2,
                "query_rank": 2,
            },
        )
    with pytest.raises(ValueError, match="Invalid CSTM"):
        DSparkCSTMMemory(
            config,
            {
                "lookup_version": "exact_radix_v1",
                "entry_counts": [3],
                "candidate_count": 2,
                "query_rank": 2,
            },
        )
