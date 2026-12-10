#!/usr/bin/env bash
# Serve an Inkling 2 Mini checkpoint with vLLM and score its answers to the constraint tasks: one answer per task and
# seed at reasoning effort low, temperature 1, up to 4,096 tokens (the settings of the training rollouts), then the
# strict and loose score table over the seeds. Runs in vllm/vllm-openai v0.35.0, the first release that serves Mini.
# The model is a Hub id or a directory; a LoRA adapter is first merged into the release on local disk ($TMPDIR).
#   bash scripts/constraint_following/vllm_eval.sh thinkingmachines/Inkling-2-Mini \
#       --tasks eval_tasks.jsonl --out /tmp/eval-base --seeds 0 1 2 [--panel general_panel.jsonl]
# --panel also answers the general regression panel once (general_panel.py), scored apart with `general_panel.py score`.
# VLLM_EXTRA_ARGS adds flags to `vllm serve`.
set -euo pipefail
model=$1
shift
tasks=""
out=""
panel=""
seeds=(0)  # `--seeds` with no values answers only the --panel
while [ $# -gt 0 ]; do
    case $1 in
        --tasks) tasks=$2; shift 2 ;;
        --out) out=$2; shift 2 ;;
        --panel) panel=$2; shift 2 ;;
        --seeds) shift; seeds=(); while [ $# -gt 0 ] && [[ $1 != --* ]]; do seeds+=("$1"); shift; done ;;
        *) echo "unknown argument $1" >&2; exit 2 ;;
    esac
done
[ -n "$tasks" ] && [ -n "$out" ] || { echo "--tasks and --out are required" >&2; exit 2; }
repo=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$out"
is_adapter='import sys; from huggingface_hub import file_exists; sys.exit(not file_exists(sys.argv[1], "adapter_config.json"))'
if [ -f "$model/adapter_config.json" ] || { [ ! -d "$model" ] && python3 -c "$is_adapter" "$model"; }; then
    merged=$(mktemp -d)/merged
    bash "$repo/scripts/constraint_following/merge_adapter.sh" "$model" "$merged" > "$out/merge.log" 2>&1 \
        || { tail -50 "$out/merge.log"; exit 1; }
    model=$merged
fi
# shellcheck disable=SC2086
vllm serve "$model" --served-model-name policy --port 8000 --reasoning-parser inkling --max-model-len 16384 \
    --gpu-memory-utilization 0.9 --enable-prefix-caching ${VLLM_EXTRA_ARGS:-} > "$out/vllm.log" 2>&1 &
server=$!
trap 'kill $server 2>/dev/null || true' EXIT
health="import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
for _ in $(seq 360); do
    if python3 -c "$health" 2>/dev/null; then
        break
    fi
    if ! kill -0 $server 2>/dev/null; then
        tail -50 "$out/vllm.log"
        exit 1
    fi
    sleep 5
done
python3 -c "$health" || { tail -50 "$out/vllm.log"; exit 1; }
answers=()
for seed in "${seeds[@]}"; do
    start=$SECONDS
    python3 "$repo/scripts/constraint_following/cli.py" generate --tasks "$tasks" --out "$out/answers-seed$seed.jsonl" \
        --base_url http://localhost:8000/v1 --model policy --provider vllm --seed "$seed" --temperature 1 \
        --max_tokens 4096 --workers 64 --extra_body '{"chat_template_kwargs": {"reasoning_effort": "low"}}'
    echo "seed $seed answered in $((SECONDS - start)) s"
    answers+=("$out/answers-seed$seed.jsonl")
done
if [ -n "$panel" ]; then
    start=$SECONDS
    python3 "$repo/scripts/constraint_following/general_panel.py" generate --panel "$panel" \
        --out "$out/general-answers.jsonl" --base_url http://localhost:8000/v1 --model policy
    echo "general panel answered in $((SECONDS - start)) s"
fi
if [ ${#answers[@]} -gt 0 ]; then
    python3 "$repo/scripts/constraint_following/cli.py" score --tasks "$tasks" --outputs "${answers[@]}" --by_kind \
        --json "$out/summary.jsonl"
fi
