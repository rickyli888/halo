#!/usr/bin/env bash
# Fold an Inkling 2 Mini LoRA adapter (a directory or a Hub id) into its release as a directory vLLM can serve, since
# vLLM serves no LoRA on Mini. Runs in vllm_eval.sh's vLLM image: Halo's merge tool gets the packages the image lacks
# from a directory only the merge reads, so the server keeps the image's own.
#   bash scripts/constraint_following/merge_adapter.sh <adapter> <output_dir>
set -euo pipefail
adapter=$1
merged=$2
repo=$(cd "$(dirname "$0")/../.." && pwd)
work=$(mktemp -d)
download='import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1], allow_patterns=sys.argv[2:]))'
if [ ! -d "$adapter" ]; then
    adapter=$(python3 -c "$download" "$adapter" 'adapter_*')
fi
pip install -q --root-user-action ignore --no-deps --target "$work/lib" \
    -r "$repo/scripts/constraint_following/merge_requirements.txt"
PYTHONPATH="$repo:$work/lib" python3 "$repo/scripts/after_training/merge_peft_adapters.py" \
    --adapter_dir "$adapter" --output_dir "$merged" --streaming
base=$(python3 -c "import json, sys; print(json.load(open(sys.argv[1]))['base_model_name_or_path'])" \
    "$adapter/adapter_config.json")
# The release's config, tokenizer and template files, where the merge wrote none.
release=$(python3 -c "$download" "$base" '*.json' '*.jinja' '*.txt' 'tokenizer*')
find -L "$release" -maxdepth 1 -type f ! -name '*.safetensors' -exec cp -n {} "$merged/" \;
rm -rf "$work"
