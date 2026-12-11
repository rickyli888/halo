# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: modal
- Team lead: @rickyli888
- Branch of the public fork that holds the final code: <!-- set at submission -->

## What changed and why

Inkling 2 adds a learned logit per relative position and a sink per query to its attention scores, and no flash kernel
takes either, so Halo trains it on compiled FlexAttention. We add a Triton flash kernel that takes both
(`halo/kernels/relative_flash_attention.py`); past the relative extent the scores are plain causal attention, so
FlashAttention 4 runs the far keys. The model's residuals, short convolutions, clips and gates each become one kernel
per direction. The loss splits the frozen head at a multiple of 8 rows, which keeps its matrix products on the fast
path. Where memory allows, layers keep their work instead of recomputing it (`halo/models/gradient_checkpointing.py`),
and `halo/trainers/forward_graphs.py` replays the backbone from CUDA graphs through reentrant checkpointing.

## Result

<!-- filled from result.json of the scored run; no number here before it -->

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

One B300, on this branch and on `base_commit`. <!-- minutes: from the scored run -->

## What it builds on

- [PyTorch](https://docs.pytorch.org/docs/stable/notes/cuda.html): whole-network CUDA graph capture.
- Liger Kernel's fused cross entropy and FlashAttention 4, both already in Halo.

## Limits

- Measured on one B300 only. The relative flash kernel runs on Blackwell; other GPUs keep FlexAttention.
- Captured graphs cover single-GPU SFT of Inkling 2 and help only where a batch's shape repeats. The attention kernels
  compile the first time some lengths appear, so the first steps over new lengths can be slower than on the base commit.
- FlashAttention 4 takes the far keys only past 2,048 tokens, on unpacked, unpadded rows.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @rickyli888, 2026-12-08
