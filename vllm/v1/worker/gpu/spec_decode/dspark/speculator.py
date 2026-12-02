# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark speculator: semi-autoregressive parallel drafting.

DSpark drafts a block of ``num_speculative_tokens`` tokens in one parallel pass
(reusing the DFlash machinery: context-KV precompute + a query-block forward),
then injects intra-block dependency with a lightweight sequential Markov head.

Differences from DFlash:
  * Anchor-as-first-prediction: each request emits exactly ``N =
    num_speculative_tokens`` query tokens (anchor + N-1 noise), NOT ``1 + N``.
    Every query position is a prediction (the anchor predicts the first draft
    token), so we sample at all N positions and ``sample_pos = query_pos + 1``
    (standard next-token), whereas DFlash's masks sit AT the predicted position.
    This is the ``sample_from_anchor`` path in the shared prepare-inputs kernel.
    Checkpoints with ``sample_from_anchor=False`` use the DFlash ``1 + N``
    layout. Only the N masks predict, starting with the anchor as Markov input.
  * Sequential Markov sampling: instead of DFlash's single parallel sample, we
    sample left-to-right, adding a prefix-dependent Markov bias derived from the
    previously sampled token at each step.

CUDA graphs (FULL, mirroring DFlash) cover the whole draft step: the parallel
backbone forward AND the sequential Markov sampling.
"""

import os
from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.model_executor.models.qwen3_dspark_cstm import DSparkCSTMMemory, cstm_history
from vllm.model_executor.models.qwen3_dspark_engram import (
    DSparkEngramMemory,
    engram_history,
)
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.dspark.utils import load_dspark_model

logger = init_logger(__name__)


class DSparkSpeculator(DFlashSpeculator):
    _speculator_name = "DSpark"
    engram: DSparkEngramMemory | None = None

    def __init__(
        self, vllm_config: VllmConfig, device: torch.device, all_token_ids: torch.Tensor
    ):
        super().__init__(vllm_config, device)

        # Whether to sample from the anchor position. When True, uses anchor-as-first
        # (N slots, each position predicts the next token). When False, uses 1+N
        # fill-in block (anchor is a bonus token).
        self.sample_from_anchor = getattr(
            self.draft_model_config.hf_config, "sample_from_anchor", True
        )
        if self.sample_from_anchor:
            self.num_query_per_req = self.num_speculative_steps
        else:
            self.num_query_per_req = 1 + self.num_speculative_steps

        # DSpark consumes mean-pooled target aux hidden states at the target
        # layers, combined to hidden_size via main_proj. Store that combined
        # main_x (hidden_size wide). DSpark does not use the same pre-allocated buffer
        # that DeepSeek-V4's MTP uses.
        draft_hidden = self.draft_model_config.get_hidden_size()
        self.hidden_states = torch.zeros(
            self.max_num_tokens, draft_hidden, dtype=self.dtype, device=device
        )

        self._step_cols = torch.arange(
            self.num_speculative_steps, dtype=torch.int32, device=device
        )

        self._anchor_idx = (
            torch.arange(self.max_num_reqs, dtype=torch.int64, device=device)
            * self.num_query_per_req
        )

        # Reduced-vocab probabilistic drafting only; set in load_draft_model.
        self._d2t_scatter_index: torch.Tensor | None = None
        self._draft_scatter_buf: torch.Tensor | None = None
        self._draft_topk: int | None = getattr(
            self.draft_model_config.hf_config, "dspark_draft_topk", None
        )

        self.ngram_trace_logits = self.ngram_trace_stamps = None
        self.ngram_trace_off_logits = self.ngram_trace_off_stamps = None
        paired_trace = os.environ.get("VLLM_NGRAM_TRACE_PAIRED", "0")
        if paired_trace not in ("0", "1"):
            raise ValueError("VLLM_NGRAM_TRACE_PAIRED must be 0 or 1")
        if paired_trace == "1" and not os.environ.get("VLLM_NGRAM_TRACE_DIR"):
            raise ValueError("Paired trace requires VLLM_NGRAM_TRACE_DIR")
        if os.environ.get("VLLM_NGRAM_TRACE_DIR"):
            self.ngram_trace_logits = torch.empty(
                (self.max_num_reqs, self.num_speculative_steps, self.vocab_size),
                dtype=self.draft_logits_spec(vllm_config)[0],
                device=device,
            )
            self.ngram_trace_stamps = torch.full(
                (self.max_num_reqs, self.num_speculative_steps),
                -1,
                dtype=torch.int64,
                device=device,
            )

            if paired_trace == "1":
                self.ngram_trace_off_logits = torch.empty_like(self.ngram_trace_logits)
                self.ngram_trace_off_stamps = torch.full_like(
                    self.ngram_trace_stamps, -1
                )

        self.all_token_ids = all_token_ids
        self.use_confidence_head: bool = False

    def load_draft_model(
        self,
        target_model: torch.nn.Module,
        target_attn_layer_names: set[str],
    ) -> torch.nn.Module:
        model = load_dspark_model(target_model, self.vllm_config)
        memory = getattr(
            getattr(getattr(model, "model", None), "markov_head", None), "memory", None
        )
        self.engram = memory if isinstance(memory, DSparkEngramMemory) else None
        self.cstm = memory if isinstance(memory, DSparkCSTMMemory) else None
        if self.cstm is not None and model.draft_id_to_target_id is not None:
            # Candidate ids live in the target vocabulary; scattering them onto
            # a reduced draft-vocabulary logit buffer is not supported yet.
            raise ValueError("CSTM does not support reduced-vocabulary drafts")
        self.pos0_no_markov = bool(
            getattr(getattr(model, "model", None), "pos0_no_markov", False)
        )
        if self.ngram_trace_off_logits is not None and self.engram is None:
            raise ValueError("Paired ngram trace requires an Engram draft model")
        # Reduced draft vocab: probabilistic rejection sampling indexes draft
        # logits by target id, so precompute the draft->target column map and a
        # scratch buffer to scatter logits into target vocab before sampling.
        if self.ngram_trace_logits is not None and (
            model.draft_id_to_target_id is not None or self._draft_topk is not None
        ):
            raise ValueError(
                "Ngram trace requires full-vocabulary DSpark without draft_topk"
            )
        if self.draft_logits is not None and model.draft_id_to_target_id is not None:
            d2t = model.draft_id_to_target_id
            self._d2t_scatter_index = (
                torch.arange(d2t.shape[0], device=d2t.device) + d2t
            )
            # -inf once; the per-step scatter overwrites the draft->target
            # columns. Kept separate from draft_logits to avoid aliasing.
            self._draft_scatter_buf = torch.full(
                (self.max_num_reqs, self.vocab_size),
                float("-inf"),
                dtype=self.draft_logits.dtype,
                device=self.device,
            )
        self.use_confidence_head = (
            self.enable_adaptive_verification
            and model.model.confidence_head is not None
        )
        if self.use_confidence_head:
            # The acceptance estimator is not needed when a trained confidence head
            # is available.
            self.use_acceptance_estimator = False
        return model

    def _sample_logits(
        self,
        logits: torch.Tensor,
        idx_map: torch.Tensor,
        sample_pos: torch.Tensor,
        step: int,
    ) -> torch.Tensor:
        if self.ngram_trace_logits is not None:
            if logits.shape[-1] != self.ngram_trace_logits.shape[-1]:
                raise ValueError("Ngram trace vocabulary width mismatch")
            from vllm.v1.worker.gpu.spec_decode.ngram_trace_cache import (
                cache_trace_logits,
            )

            cache_trace_logits(
                logits,
                idx_map,
                sample_pos,
                self.ngram_trace_logits,
                self.ngram_trace_stamps,
                step,
            )
        self._maybe_predict_acceptance(logits, idx_map, self._step_cols[step])
        if self.draft_logits is None:
            draft_ids = logits.argmax(dim=-1)
            return self.model.map_draft_to_target(draft_ids)

        # Probabilistic sampling and rejection operate in target-vocabulary
        # space. A reduced draft vocabulary is scattered into its target rows.
        if self._d2t_scatter_index is not None:
            assert self._draft_scatter_buf is not None
            buf = self._draft_scatter_buf[: logits.shape[0]]
            buf.index_copy_(1, self._d2t_scatter_index, logits.to(buf.dtype))
            logits = buf

        # sample_pos is the predicted token's position P. Sampling keys a draw
        # by the position before the sampled token, P-1.
        sampler = (
            gumbel_sample
            if self.draft_watermarker is None
            else self.draft_watermarker.sample
        )
        return sampler(
            logits,
            idx_map,
            self.temperature,
            self.seeds,
            sample_pos - 1,
            apply_temperature=True,
            is_drafting=True,
            logits_cache=self.draft_logits,
            logits_cache_col=self._step_cols[step],
            use_fp64=self.use_fp64_gumbel,
        )

    def _sample_sequential(self, num_reqs: int, head_hidden: torch.Tensor) -> None:
        if self._draft_topk is not None:
            self._sample_sequential_topk(num_reqs, head_hidden)
            return

        # Sequential Markov sampling over the backbone's output hidden states.
        n_spec = self.num_speculative_steps
        num_sample = num_reqs * n_spec
        # Per-(req, position) head hidden, ordered (req, step).
        sample_hidden = head_hidden[self.sample_indices[:num_sample]]
        # Draft-vocab logits; sampled ids are remapped to target vocab below.
        base_logits = self.model.compute_draft_logits(sample_hidden)
        vocab_size = base_logits.shape[-1]
        base_logits = base_logits.view(num_reqs, n_spec, vocab_size)

        idx_map = self.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)
        sample_pos = self.sample_pos[:num_sample].view(num_reqs, n_spec)
        confidence_markov_embeds = []

        # Anchor (bonus) token per request = the input id at query offset 0,
        # read via the precomputed persistent index (fixed buffer for capture).
        prev = self.input_buffers.input_ids[self._anchor_idx[:num_reqs]]

        if self.engram is not None:
            queries = self.engram.query_norm(self.engram.query(sample_hidden)).reshape(
                num_reqs, n_spec, -1
            )
            modulation = self.engram.modulation(sample_hidden)
            if modulation is not None:
                modulation = modulation.reshape(num_reqs, n_spec, -1)
            older, previous = engram_history(
                self.all_token_ids, idx_map[:, 0], sample_pos[:, 0] - 1
            )
        if self.cstm is not None:
            # The context query is precomputed for every draft position so the
            # sequential critical path only performs lookup -> dot -> scatter.
            q_3d = self.cstm.project_query(sample_hidden).reshape(num_reqs, n_spec, -1)
            older, previous = cstm_history(
                self.all_token_ids, idx_map[:, 0], sample_pos[:, 0] - 1
            )

        for i in range(n_spec):
            # Sequential stage: Markov bias from the previously sampled token.
            markov_embed = self.model.markov_embed(prev)
            if self.ngram_trace_off_logits is not None:
                from vllm.v1.worker.gpu.spec_decode.ngram_trace_cache import (
                    cache_trace_logits,
                )

                # Same on-trajectory history, original Markov path, no extra draw.
                off_logits = base_logits[:, i] + self.model.markov_bias(markov_embed)
                cache_trace_logits(
                    off_logits,
                    idx_map[:, i],
                    sample_pos[:, i],
                    self.ngram_trace_off_logits,
                    self.ngram_trace_off_stamps,
                    i,
                )
            if self.use_confidence_head:
                confidence_markov_embeds.append(markov_embed)
            if self.engram is not None:
                if self.pos0_no_markov and i == 0:
                    # Ablation: position 0 keeps the backbone logits; the
                    # engram history still advances for later positions.
                    older, previous = previous, prev.long()
                else:
                    markov_embed = markov_embed + self.engram.correction(
                        queries[:, i],
                        older,
                        previous,
                        prev,
                        None if modulation is None else modulation[:, i],
                    )
                    older, previous = previous, prev.long()
            if self.pos0_no_markov and i == 0:
                # Ablation: position 0 keeps the backbone logits; the CSTM
                # history chain still advances for later positions.
                logits_i = base_logits[:, i]
                if self.cstm is not None:
                    older, previous = previous, prev.long()
            else:
                bias = self.model.markov_bias(markov_embed)
                logits_i = base_logits[:, i] + bias
                if self.cstm is not None:
                    entries = self.cstm.lookup_entry(older, previous, prev)
                    logits_i = self.cstm.correct(entries, q_3d[:, i], logits_i)
                    older, previous = previous, prev.long()
            draft_sampled_i = self._sample_logits(
                logits_i, idx_map[:, i], sample_pos[:, i], i
            )
            self.draft_tokens[:num_reqs, i] = draft_sampled_i
            prev = draft_sampled_i

        if self.use_confidence_head:
            confidence = self.model.compute_confidence(
                sample_hidden,
                torch.stack(confidence_markov_embeds, dim=1).flatten(0, 1),
            )
            self.draft_token_confidence_probs[:num_reqs] = confidence.view(
                num_reqs, n_spec
            )

    def _sample_sequential_topk(self, num_reqs: int, head_hidden: torch.Tensor) -> None:
        """Apply the sequential Markov head only to top-k base-logit candidates.

        Candidate selection is done once for all draft positions. At each
        sequential step, the selected logits are corrected in place and every
        other entry is set to ``-inf``. The normal dense sampling and rejection
        paths then consume that truncated distribution unchanged.
        """
        assert self._draft_topk is not None
        n_spec = self.num_speculative_steps
        num_sample = num_reqs * n_spec
        sample_hidden = head_hidden[self.sample_indices[:num_sample]]
        base_logits = self.model.compute_draft_logits(sample_hidden)
        base_logits = base_logits.view(num_reqs, n_spec, -1)
        base_values, draft_indices = base_logits.topk(self._draft_topk, dim=-1)
        # Reuse the dense backbone output as the normal sampler's input. Fill
        # once for all positions, then scatter only the corrected candidates
        # during the sequential loop.
        base_logits.fill_(float("-inf"))
        idx_map = self.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)
        sample_pos = self.sample_pos[:num_sample].view(num_reqs, n_spec)
        confidence_markov_embeds = []
        prev = self.input_buffers.input_ids[self._anchor_idx[:num_reqs]]

        if self.engram is not None:
            queries = self.engram.query_norm(self.engram.query(sample_hidden)).reshape(
                num_reqs, n_spec, -1
            )
            modulation = self.engram.modulation(sample_hidden)
            if modulation is not None:
                modulation = modulation.reshape(num_reqs, n_spec, -1)
            older, previous = engram_history(
                self.all_token_ids, idx_map[:, 0], sample_pos[:, 0] - 1
            )
        if self.cstm is not None:
            # The context query is precomputed for every draft position so the
            # sequential critical path only performs lookup -> dot -> scatter.
            q_3d = self.cstm.project_query(sample_hidden).reshape(num_reqs, n_spec, -1)
            older, previous = cstm_history(
                self.all_token_ids, idx_map[:, 0], sample_pos[:, 0] - 1
            )

        for i in range(n_spec):
            markov_embed = self.model.markov_embed(prev)
            if self.use_confidence_head:
                confidence_markov_embeds.append(markov_embed)
            if self.engram is not None:
                if self.pos0_no_markov and i == 0:
                    # Ablation: position 0 keeps the backbone logits; the
                    # engram history still advances for later positions.
                    older, previous = previous, prev.long()
                else:
                    markov_embed = markov_embed + self.engram.correction(
                        queries[:, i],
                        older,
                        previous,
                        prev,
                        None if modulation is None else modulation[:, i],
                    )
                    older, previous = previous, prev.long()
            if self.pos0_no_markov and i == 0:
                # Scatter the untouched base values: the buffer was filled
                # with -inf, so without this the sampler would see no
                # candidates at position 0.
                base_logits[:, 0].scatter_(-1, draft_indices[:, 0], base_values[:, 0])
                logits_i = base_logits[:, 0]
                if self.cstm is not None:
                    older, previous = previous, prev.long()
            else:
                logits_i = self.model.apply_markov_bias_gathered(
                    markov_embed,
                    base_logits[:, i],
                    base_values[:, i],
                    draft_indices[:, i],
                )
                if self.cstm is not None:
                    # Candidate corrections outside the top-k set are silently
                    # ignored (-inf + finite stays -inf), consistent with the
                    # top-k restriction on the proposal set.
                    entries = self.cstm.lookup_entry(older, previous, prev)
                    logits_i = self.cstm.correct(entries, q_3d[:, i], logits_i)
                    older, previous = previous, prev.long()
            draft_sampled_i = self._sample_logits(
                logits_i, idx_map[:, i], sample_pos[:, i], i
            )
            self.draft_tokens[:num_reqs, i] = draft_sampled_i
            prev = draft_sampled_i

        if self.use_confidence_head:
            confidence = self.model.compute_confidence(
                sample_hidden,
                torch.stack(confidence_markov_embeds, dim=1).flatten(0, 1),
            )
            self.draft_token_confidence_probs[:num_reqs] = confidence.view(
                num_reqs, n_spec
            )

    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        # Full draft step (captured under CUDA graph): parallel backbone forward
        # then sequential Markov sampling over its hidden state outputs.
        head_hidden = self._run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )
        self._sample_sequential(num_reqs, head_hidden)
