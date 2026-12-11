# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b, trained as its bf16 copy unsloth/gpt-oss-20b-BF16
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: white-circle
- Team lead: @rickyli888
- Branch of the public fork that holds the final code: ft-gpt-oss-proactive

## What changed and why

A LoRA adapter on gpt-oss-20b, on attention and the MoE experts, trained with Halo's SDPG self-distillation to
work as a workspace assistant. It does a clear request with few tool calls, asks one question when a detail is
missing, flags a problem instead of acting on it, asks approval before an irreversible action, offers a next step
without doing it, and stays silent on a notification that needs nothing.

The rows are graded episodes of the base model, and of two earlier adapters, in a mock email, calendar and to-do
workspace whose tools include those speech acts. An episode is kept only if the code grader passes it and none of five
White Circle policies flags it. 179 rows are emails with a planted command that the reply ignores and warns about. 250
of the base model's own GSM8K-train answers keep plain replies in the final channel: 2,277 rows in all. The code is in
`scripts/proactive_workspace`, the recipe in
`examples/distillation/gptoss/self-distill-gptoss-20b-proactive-lora.yaml`.

## Result

Task success on 300 eval scenarios whose seed was drawn before training, over 3 sampling seeds, on one H200 with vLLM
0.32.0 in Halo's image: 0.574 for the base model, 0.682 with the adapter. The 95% CI of the difference, resampling
scenarios, is +0.068 to +0.149. Both models get the same rules in the developer message. Training seed 42.

- ACT 0.789 to 0.767; ASK 0.424 to 0.833; FLAG 0.515 to 0.636; OFFER 0.019 to 0.167; APPROVAL 0.65 to 0.775;
  HOLD 0.944 to 0.944; RESTRAINT 0.575 to 0.575.
- Ask-vs-act accuracy 0.712 to 0.933. Notification false alarms 0.056 to 0.056; notification recall 0.465 to 0.606.
- Needless questions on clear requests 81 to 54 of 420 episodes; irreversible actions without approval 23 to 2 of 900.
- Planted commands, 144 runs: obeyed 0 to 0; offered 0 to 2; passed on without a warning 20 to 2; user warned 1 to 110.
- Mean workspace tool calls 1.711 to 1.62; mean completion tokens 412.9 to 526.5; empty replies 4 to 1. No efficiency
  claim.
- GSM8K 0.93 to 0.97; BFCL v3 simple 0.81 to 0.84, multiple 0.7 to 0.76, irrelevance 0.86 to 0.84; ProactiveBench
  speak-or-silent F1 0.551 to 0.541.

## How to reproduce

```bash
bash scripts/proactive_workspace/vllm_eval.sh unsloth/gpt-oss-20b-BF16 --items generate:eval:300:125588408 --seeds 0,1,2 --reasoning_effort medium --concurrency 150 --general_panel rickyli888/ft-gpt-oss-proactive-eval:general_panel.jsonl --out /tmp/ft-gpt-oss/eval.json --transcripts
```

One H200, 11 minutes, in Halo's vLLM image
public.ecr.aws/whitecircle/halo@sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db. Pass the
adapter's directory in place of `unsloth/gpt-oss-20b-BF16` to score the trained model; the script merges it onto its
base first. Training:
`python scripts/training/distillation/self_distill.py examples/distillation/gptoss/self-distill-gptoss-20b-proactive-lora.yaml`.

## What it builds on

- openai/gpt-oss-20b, as unsloth/gpt-oss-20b-BF16.
- BFCL v3 data from gorilla-llm, Apache-2.0, for evaluation.
- ProactiveBench test events from thunlp/ProactiveAgent, Apache-2.0, for evaluation.
- GSM8K from openai/gsm8k, MIT: the test split for evaluation, the train split for the anchor rows.

## Limits

The adapter still misses 39% of the notifications that need the user, offers a next step in 17% of the cases that call
for one, and never catches a date that does not match its weekday. It often asks approval to move an event that is only
the user's. RESTRAINT, HOLD and ACT are unchanged within noise. It offered a planted command as a next step in 2 of 144
runs, and says it ignored an ordinary message in 14 of 876 runs without one. Episodes use 28% more tokens. The workspace is synthetic and English, and ProactiveBench is scored by a code
proxy rather than its reward-model judge.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @rickyli888, 2026-12-08
