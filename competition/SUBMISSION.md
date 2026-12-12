# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): gpt-oss-20b-sft-ep2, its data on one GPU with my settings
- Best-use tracks: modal
- Team lead: @rickyli888
- Branch of the public fork that holds the final code: opt-gpt-oss
- Write-up: https://rickyli888-opt-gpt-oss-writeup.static.hf.space

## What changed and why

On one B300, gpt-oss-20b LoRA steps at short lengths spend most of their time waiting for the CPU, so I replay the step
from CUDA graphs. The expert biases were 144 separate gather and add jobs; I add them inside the activation and combine
kernels that run anyway, and pack the gate and up projections into one grouped matrix product
(`halo/kernels/gpt_oss_experts.py`). My fused LoRA layers take gpt-oss's biased attention projections, and Liger's fused
loss runs over only the positions that count toward the loss. The expert kernels match plain Halo bit for bit in bf16.

## Result

Seconds per training step on one B300, median after the first 7 steps, LoRA rank 16 on the attention projections,
frozen experts, no gradient checkpointing, the ep2 row's data. One run per side.

| Point | Plain Halo | Mine | Speedup |
|---|---|---|---|
| 1k, batch 1 | 0.0941 | 0.0412 | 2.28x |
| 4k, batch 1 | 0.1205 | 0.0946 | 1.27x |
| 4k, batch 4 | 0.3198 | 0.2657 | 1.20x, different containers |

Plain Halo at 1k ran twice in the same container (0.0905 and 0.0976 s); the table uses their mean. The 1k and 4k batch-1
points come from an earlier build of mine (replay plus the fused loss). Peak memory at 4k batch 4 fell from 113.0 to
78.6 GiB.

## How to reproduce

```bash
git worktree add ../base d18283633f241412d888c2d9a3c3858698be38bd
bash competition/gpt-oss-1gpu.sh ../base 1024 1 60
bash competition/gpt-oss-1gpu.sh . 1024 1 60
```

One B300 in `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`. The script prepares the row's data, fills in
`competition/gpt-oss-20b-lora-1gpu.yaml` and prints the median step time and peak memory. Repeat with `4096 4 14`.

## What it builds on

- [PyTorch](https://docs.pytorch.org/docs/stable/notes/cuda.html): whole-network CUDA graph capture.
- Liger Kernel's fused linear cross entropy, already in Halo.

## Limits

- One B300 and one GPU only; Halo's own gpt-oss rows use two or eight.
- Replay helps only where a batch's shape repeats. The fused expert path covers frozen bf16 experts on one rank, without
  expert LoRA or low precision.
- At 4k batch 4 the GPU is already busy, so the gain there is about 1.2x.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @rickyli888, 2026-12-08
