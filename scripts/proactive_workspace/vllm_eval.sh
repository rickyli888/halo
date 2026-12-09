#!/usr/bin/env bash
# Serve a gpt-oss checkpoint in Halo's vLLM image (harmony off, Halo's gpt-oss text tool and reasoning parsers, Halo's
# harmony template) and play proactive_eval.py against it. Everything after the model goes to proactive_eval.py.
# A LoRA adapter directory is first merged onto its base, on local disk ($TMPDIR), and the merge is served.
# VLLM_CLIENT names another client script that takes --backend, --base_url and --model (anchor_rows.py).
#   bash scripts/proactive_workspace/vllm_eval.sh unsloth/gpt-oss-20b-BF16 \
#       --items rickyli888/ft-gpt-oss-proactive-eval:eval --seeds 0 --out /tmp/base.json
set -euo pipefail
model=$1
shift
repo=$(cd "$(dirname "$0")/../.." && pwd)
log=${VLLM_LOG:-$(mktemp)}
tokenizer=$model
if [ -f "$model/adapter_config.json" ]; then
    work=$(mktemp -d)
    pip install -q --root-user-action ignore --no-deps --target "$work/lib" \
        -r "$repo/scripts/proactive_workspace/merge_requirements.txt"
    PYTHONPATH="$repo:$work/lib" python3 "$repo/scripts/after_training/merge_peft_adapters.py" \
        --adapter_dir "$model" --output_dir "$work/merged" --streaming
    tokenizer=$(python3 -c "import json, sys; print(json.load(open(sys.argv[1]))['base_model_name_or_path'])" \
        "$model/adapter_config.json")
    model=$work/merged
fi
vllm serve "$model" --tokenizer "$tokenizer" --port 8000 --gpu-memory-utilization 0.9 --enable-prefix-caching \
    --enable-auto-tool-choice --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py --tool-call-parser gpt_oss_text \
    --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss \
    --chat-template "$repo/jinja-templates/gpt-oss/gpt-oss-harmony.jinja" > "$log" 2>&1 &
server=$!
trap 'kill $server 2>/dev/null || true' EXIT
health="import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
for _ in $(seq 180); do
    if python3 -c "$health" 2>/dev/null; then
        break
    fi
    if ! kill -0 $server 2>/dev/null; then
        tail -50 "$log"
        exit 1
    fi
    sleep 5
done
python3 -c "$health" || { tail -50 "$log"; exit 1; }
python3 "$repo/${VLLM_CLIENT:-scripts/proactive_workspace/proactive_eval.py}" --backend openai \
    --base_url http://localhost:8000/v1 --model "$model" "$@"
