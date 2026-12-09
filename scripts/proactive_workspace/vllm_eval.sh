#!/usr/bin/env bash
# Serve a gpt-oss checkpoint in Halo's vLLM image (harmony off, Halo's gpt-oss text tool and reasoning parsers, Halo's
# harmony template) and play proactive_eval.py against it. Everything after the model goes to proactive_eval.py.
#   bash scripts/proactive_workspace/vllm_eval.sh unsloth/gpt-oss-20b-BF16 \
#       --items rickyli888/ft-gpt-oss-proactive-eval:eval --seeds 0 --out /tmp/base.json
set -euo pipefail
model=$1
shift
repo=$(cd "$(dirname "$0")/../.." && pwd)
log=${VLLM_LOG:-$(mktemp)}
vllm serve "$model" --port 8000 --gpu-memory-utilization 0.9 --enable-prefix-caching \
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
python3 "$repo/scripts/proactive_workspace/proactive_eval.py" --backend openai --base_url http://localhost:8000/v1 \
    --model "$model" "$@"
