# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): gemma4-26b-a4b-sft-ep2
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: <!-- @github-handle -->
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

Halo's Liger fused linear cross-entropy now serves Gemma 4's text class and its multimodal wrapper, on by default, and applies the final-logit softcap inside the kernel, so the `[tokens, 262144]` logits plane is never materialized (`halo/model_loading/liger/`). Its logits chunks are sized to 256 MiB rather than Liger's default, which splits every step into about 64 chunks that each re-read the 1.48 GB head, and the head gradient sums over the chunks in fp32. Gemma 4's global attention layers have 512-wide heads, which no FlashAttention kernel takes; they now run a Triton flash forward and a chunked tensor-core backward in memory linear in the row (`halo/kernels/wide_head_attention.py`, dispatched from `halo/models/attention/sdpa_flex_sliding.py`) instead of matmul or mem-efficient SDPA attention.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @rickyli888, 2026-12-08
