# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: none
- Team lead: @rickyli888
- Branch of the public fork that holds the final code: ft-gemma-ask-or-act

## What changed and why

Gemma 4 26B-A4B often guesses when a request leaves out a detail it needs, and often does not notice when a
request is impossible. A LoRA adapter on its attention, trained with Halo's SMPO, makes it ask one short question in
the first case, say what is wrong in the second, and otherwise just answer.

We apply matched-pair preference training, an idea from IOPO (arXiv 2411.06208), to ask-or-answer decisions. Prompts
come in pairs that differ by one detail, dropped or made impossible, so the right decision on one is the wrong decision
on the other. A habit such as "always ask" fails half of every pair. The 1,740 preference pairs are the base model's own
sampled answers, sorted by a rule grader. The code is in `scripts/ask_or_act`, the recipe in
`examples/preference/gemma4/smpo-gemma4-26b-a4b-ask-or-act-lora-ep2.yaml`.

## Result

Share of 480 new requests answered right, over 3 sampling seeds, on one H200 in Halo's image: 0.656 for the base model,
0.897 with the adapter. The 95% CI of the difference is +0.214 to +0.268 resampling requests, and +0.201 to +0.279
resampling their phrasing templates. Training seed 42.

- Part of the gain is reply style: if any reply that asks for the missing detail passes, the base model scores 0.762.
- Given our rules as a system prompt, the base model scores 0.848 on one seed, where the adapter scores 0.898.
- By kind: ASK 0.15 to 0.965; ACT 0.965 to 0.935; FLAG 0.538 to 0.725; consistent twins 0.971 to 0.963.
- Request types held out of training 0.563 to 0.848; in distribution 0.687 to 0.913.
- Needless questions on complete requests 0.0 to 0.044; false flags 0.004 to 0.029.
- GSM8K 0.967 to 0.947; ARC-Challenge 0.987 to 0.987.

## How to reproduce

```bash
python scripts/ask_or_act/eval_proactive.py run --seeds 0 1 2 --item_seed 1033712739 --output_dir /tmp/ask-or-act/run
```

One H200, 29 minutes for the base model, in public.ecr.aws/whitecircle/halo:hopper-1.3.0. Add `--adapter <checkpoint>` to
score the trained model.

## What it builds on

- google/gemma-4-26B-A4B-it.
- IOPO, Zhang et al., arXiv 2411.06208: training on prompt pairs whose right answers swap. The loss is Halo's SMPO.
- GSM8K (openai/gsm8k, MIT) and ARC-Challenge (allenai/ai2_arc, CC BY-SA 4.0), for evaluation only.

## Limits

The adapter flags 1 of 66 wrong weekdays. Needless questions at 4.4% miss our own 4% limit. On request types held out
of training it asks a needless question on 15% of the consistent twins and flags a problem that is not there on 12%, and
its lead over the base model given our rules is not conclusive. We corrected the grader after the final run, because it
failed plainly right replies, and graded every model's saved replies again. On 3 of 150 GSM8K questions it re-reads the problem for
a missing detail until it runs out of tokens. The request types and the grader are those of an earlier test we read
while choosing the data; only the requests are new. Single-turn, English, synthetic, no tools.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @rickyli888, 2026-12-08
