# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: none
- Team lead: @rickyli888
- Branch of the public fork that holds the final code: ft-inkling-constraints

<!-- TODO(user): the submitted checkpoint is undecided, the SFT adapter (measured below) or the DPO adapter (not
evaluated). finetune.checkpoint in submission.yaml stays blank until it is chosen. -->

## What changed and why

An attention LoRA on Inkling 2 Mini, trained with Halo's SFT at reasoning effort low, to follow 4 to 8 checkable
rules at once while summarizing, explaining or extracting from a real web page, the weakness Mini's release names.
Each training row is the shortest answer that meets every rule, with its reasoning, chosen from 8 samples of Mini
itself, or of Inkling 2 Small where Mini never passed. The pages are 320 openly licensed web pages, split by page so
no eval page reaches training. The code is in `scripts/constraint_following` and the recipe in
`examples/sft/inkling2/inkling2-mini-constraints-lora.yaml`. A DPO run from the base on Mini's own near-miss and
cut-off pairs did not move the policy and was not evaluated.

## Result

Strict prompt-level accuracy on 176 tasks over 44 held-out pages, 3 sampling seeds, one H200 with vLLM v0.35.0, effort
low: 0.593 for the base model, 0.616 with the adapter. The paired 95% CI of the difference is -0.023 to +0.068, so the
gain is within noise. Training seed 42.

- Strict per seed: base 0.597, 0.591, 0.591; adapter 0.648, 0.602, 0.597.
- Loose accuracy 0.665 to 0.682; share of rules met per answer 0.91 to 0.906.
- Answers cut off at 4,096 tokens with no answer: 2 to 9 of 528.
- Rule kinds on seed 0: word count 0.8 to 0.873, numbered list 0.875 to 1.0, markdown table 0.842 to 0.877, uppercase
  0.588 to 0.618, bold highlights 0.9 to 0.94, excluded keywords 0.929 to 0.976; quote from document 1.0 to 0.905,
  paragraph count 1.0 to 0.885, no commas 1.0 to 0.929.
- General panel at seed 0, base vs adapter: GSM8K 0.96 vs 0.96, MMLU 0.91 vs 0.87, IFEval strict 0.84 vs 0.81 and loose 0.86 vs 0.85. None is significant (MMLU McNemar p = 0.125; IFEval scores two prompts at random, so it moves by a point or two between scorings), but every MMLU change goes against the adapter.

## How to reproduce

```bash
bash scripts/constraint_following/vllm_eval.sh thinkingmachines/Inkling-2-Mini --tasks scripts/constraint_following/eval_data/eval_tasks.jsonl --out /tmp/ft-inkling/eval --seeds 0 1 2 --panel scripts/constraint_following/eval_data/general_panel.jsonl
```

One H200, 11 minutes, in vllm/vllm-openai@sha256:6c27307dbe2b3a583956105529245b6a5d06c69c8892f538a049468321ca06d2.
Pass the merged adapter's directory in place of `thinkingmachines/Inkling-2-Mini` to score the trained model; vLLM
serves no LoRA on Mini, so the adapter is merged with `merge_peft_adapters.py --streaming` first. Training:
`python scripts/training/sft.py examples/sft/inkling2/inkling2-mini-constraints-lora.yaml` with the recipe's dataset
line pointed at the SFT rows. `scripts/constraint_following/hf_jobs.py` runs every step on Hugging Face Jobs.

## What it builds on

- thinkingmachines/Inkling-2-Mini, Apache-2.0; training answers from thinkingmachines/inkling-2-mini and
  thinkingmachines/inkling-2-small through OpenRouter.
- 320 openly licensed pages (GOV.UK, NASA, the US Federal Register, Kubernetes and MDN docs, arXiv abstracts, GitHub
  READMEs, Wikipedia, EFF, Creative Commons, Mozilla Hacks, Wikimedia Diff), each task keeping its page's licence.
- GSM8K (openai/gsm8k, MIT), MMLU (cais/mmlu, MIT) and IFEval (google/IFEval, Apache-2.0, scored with lm_eval), for
  evaluation only.

## Limits

The strict gain is within noise, and answers cut off at the token limit rise: the adapter more often counts words
or sentences in its reasoning until it runs out of tokens. Halo trains over the experts dequantized to bf16 while
vLLM serves them in NVFP4. The eval has 176 tasks on 44 pages, English only, scored by our own rule checkers. The
general panel is one seed of 100 items per set, so it can only catch a large drop.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @rickyli888, 2026-12-08
