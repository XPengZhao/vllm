# Candidate-conditioned DSpark Engram

This branch serves SpecForge exports with `dflash_config.engram.readout="candidate"`.
Use the existing DSpark serving command and point the speculative model path to
the Candidate HF export. The speculative token count must match the trained
block size (7 for the supplied Qwen3-4B configuration).

Each step computes the original backbone + W2(W1(previous token)) logits,
selects the configured Top-K candidates (32 by default), and adds the shared
candidate scorer's outputs at those vocabulary entries. Sampling and draft
probability caching retain the complete vocabulary. `dspark_draft_topk` is a
separate truncation feature and is rejected for this readout, as are reduced
output vocabularies and pipeline parallelism greater than one.

The scorer consumes the backbone hidden, the previous token's and candidate's
frozen target input embeddings, and causal Engram memory. Target embeddings are
read through the target embedding module, retaining its tensor-parallel lookup
behavior. The draft mask embedding is not used. `use_memory=false` is supported.
Tables are packed in exported order, and all scorer weights are required.

The sequential loop updates its two-token history after each draft step. At the
next verification round it rebuilds history from the committed request tokens;
there is no new persistent Candidate state or KV cache. Candidate dimensions and
readout branches are fixed at model initialization. Lookup, Top-K and scoring
use device tensor operations during graph capture, with no metadata-dependent
zero-output branch.

Local validation: FP32/BF16 outputs match the actual SpecForge Candidate module
with identical weights, including the no-memory ablation. CPU unit checks cover
weight packing, full-vocabulary corrections, zero-output initialization, both
anchor layouts, and seven-step sampling after request reordering. Full-graph
tracing is checked with changed inputs after empty-history warmup. CUDA graph
replay tests are included but require a GPU; model-level serving and multi-GPU
execution must be validated on the serving machine.
