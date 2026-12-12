# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): gemma4-26b-a4b-sft-ep2
- Best-use tracks: none
- Team lead: @rickyli888
- Branch of the public fork that holds the final code: opt-gemma
- Write-up: https://rickyli888-opt-gemma-writeup.static.hf.space

## What changed and why

Halo switched its Liger fused linear cross entropy off for Gemma 4: it refused Gemma's final-logit softcap and skipped
the multimodal wrapper. I pass the softcap through to Liger's kernel and let the text class and the wrapper use it, on
by default, so the `[tokens, 262144]` logits plane is never materialized (`halo/model_loading/liger/`). Its logits
chunks are sized to 256 MiB, 512 rows on Gemma 4, instead of Liger's default of about 64 chunks per step, each of which
re-reads the 1.48 GB head. A Triton kernel for the 512-wide global attention layers ships behind
`HALO_WIDE_HEAD_FLASH=1`, off by default because its backward does not match the matmul path on real activations.

## Result

Seconds per training step on two H200s, the `gemma4-26b-a4b-sft-ep2` row's settings, both versions in the same
container, median of steps 6 to 200.

| Point | Plain Halo | Mine | Speedup |
|---|---|---|---|
| 1k, batch 1 | 0.3380 | 0.3241 | 1.04x |
| 2k, batch 2 | 0.5121 | 0.4990 | 1.03x |
| 4k, batch 1 | 0.5314 | 0.5187 | 1.02x |

Step-1 losses match plain Halo within 0.023%, 0.008% and 0.005%; the mean loss of steps 2 to 200 within 0.49%, 0.16%
and 0.06%, against 0.128% between two plain runs.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 1024x1
```

Two H200s in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, on this branch and on `base_commit`. Repeat with
`--point 2048x2` and `--point 4096x1`.

## What it builds on

- Liger Kernel's fused linear cross entropy, already in Halo.

## Limits

- The gain is small, 1.02x to 1.04x, because the loss is a small share of the step.
- Three points on two H200s, not the kit's full run.
- The wide-head attention kernel is off by default.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @rickyli888, 2026-12-08
