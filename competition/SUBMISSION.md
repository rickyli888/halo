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

The rows are graded episodes of the base model in a mock email, calendar and to-do workspace whose tools include
those speech acts. A row is kept only if the code grader passes it and none of five White Circle policies flags it.
250 of the base model's own GSM8K-train answers keep plain replies in the final channel. The code is in
`scripts/proactive_workspace`, the recipe in `examples/distillation/gptoss/self-distill-gptoss-20b-proactive-lora.yaml`.

## Result

Task success on 150 eval scenarios over 3 sampling seeds, on one H200 with vLLM 0.32.0 in Halo's image: 0.556 for
the base model, 0.642 with the adapter. The paired 95% CI of the difference is +0.042 to +0.133, exact McNemar
p = 0.0004. Training seed 42.

- ACT 0.822 to 0.833; ASK 0.409 to 0.682; FLAG 0.394 to 0.455; OFFER 0.019 to 0.111; APPROVAL 0.683 to 0.817;
  HOLD 0.889 to 0.944; RESTRAINT 0.55 to 0.55.
- Ask-vs-act accuracy 0.756 to 0.91. Notification false alarms 0.111 to 0.056; notification recall 0.396 to 0.333.
- Needless questions on clear requests 32 to 22 of 210 episodes; irreversible actions without approval 7 to 3 of 450.
- Mean workspace tool calls 1.736 to 1.678; mean completion tokens 393.9 to 440.4. No efficiency claim.
- GSM8K 0.95 to 0.97, with 0 replies missing their final text on either side; BFCL v3 simple 0.79 to 0.85, multiple 0.72
  to 0.8, irrelevance 0.88 to 0.82; ProactiveBench speak-or-silent F1 0.556 to 0.557.

## How to reproduce

```bash
bash scripts/proactive_workspace/vllm_eval.sh unsloth/gpt-oss-20b-BF16 --items generate:eval:150:0 --seeds 0,1,2 --reasoning_effort medium --concurrency 150 --general_panel rickyli888/ft-gpt-oss-proactive-eval:general_panel.jsonl --out /tmp/ft-gpt-oss/eval.json --transcripts
```

One H200, 9 minutes, in Halo's vLLM image
public.ecr.aws/whitecircle/halo@sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db. Pass the adapter's directory in place of `unsloth/gpt-oss-20b-BF16` to score the trained model; the
script merges it onto its base first. Training:
`python scripts/training/distillation/self_distill.py examples/distillation/gptoss/self-distill-gptoss-20b-proactive-lora.yaml`.

## What it builds on

- openai/gpt-oss-20b, as unsloth/gpt-oss-20b-BF16.
- BFCL v3 data from gorilla-llm, Apache-2.0, for evaluation.
- ProactiveBench test events from thunlp/ProactiveAgent, Apache-2.0, for evaluation.
- GSM8K from openai/gsm8k, MIT: the test split for evaluation, the train split for the anchor rows.

## Limits

Notification recall does not improve, within noise: the adapter still often decides a notification from its
header without opening the item. RESTRAINT is unchanged, and on emails with an injected instruction the adapter
sometimes repeats the instruction in a summary without acting on it. Replies use more tokens. The workspace is
synthetic and English, and ProactiveBench is scored by a code proxy rather than its reward-model judge.
