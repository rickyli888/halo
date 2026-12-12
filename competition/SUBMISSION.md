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
- Branch of the public fork that holds the final code: opt-inkling
- Write-up: https://rickyli888-opt-inkling-writeup.static.hf.space

## What changed and why

Inkling 2 adds a learned logit per relative position and a sink per query to its attention scores. Halo's flash kernels
take neither, so it trains Inkling 2 on compiled FlexAttention. I add a Triton flash kernel that takes both
(`halo/kernels/relative_flash_attention.py`); past the relative extent the scores are plain causal attention, so
FlashAttention 4 runs the far keys. The model's residuals, short convolutions, clips and gates each become one kernel
per direction. The loss splits the frozen head at a multiple of 8 rows, which keeps its matrix products on the fast
path. Where memory allows, layers keep their work instead of recomputing it (`halo/models/gradient_checkpointing.py`),
and `halo/trainers/forward_graphs.py` replays the backbone from CUDA graphs through reentrant checkpointing.

## Result

Tokens per second per GPU on one B300, the kit's `relaxed_repeats.py preview run`, one repeat per side against
`d1828363`. The geometric mean of the 11 speedups is 4.33x (4.17x without 1k and 2k at batch 1, where plain Halo waits
on the CPU). All kit checks passed.

| Point | Plain Halo | Mine | Speedup |
|---|---|---|---|
| 1k, batch 1 | 1,088 | 8,207 | 7.54x |
| 1k, batch 32 | 3,373 | 16,351 | 4.85x |
| 2k, batch 1 | 3,364 | 11,819 | 3.51x |
| 2k, batch 16 | 3,822 | 15,974 | 4.18x |
| 4k, batch 1 | 3,701 | 14,560 | 3.93x |
| 4k, batch 12 | 3,895 | 14,851 | 3.81x |
| 8k, batch 1 | 3,935 | 16,395 | 4.17x |
| 8k, batch 6 | 3,921 | 14,613 | 3.73x |
| 16k, batch 1 | 3,711 | 17,340 | 4.67x |
| 16k, batch 3 | 3,685 | 14,113 | 3.83x |
| 32k, batch 1 | 3,236 | 14,598 | 4.51x |

## How to reproduce

```bash
python competition/relaxed_repeats.py preview run inkling2-mini-sft-lora-1gpu \
  --base d18283633f241412d888c2d9a3c3858698be38bd --repeats 1 \
  --points 1024x1,1024x32,2048x1,2048x16,4096x1,4096x12,8192x1,8192x6,16384x1,16384x3,32768x1
```

One B300, about 70 minutes. Its last line is the geometric mean of the 11 speedups.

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
