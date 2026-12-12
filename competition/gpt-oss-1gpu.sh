set -euo pipefail
tree=$(cd "$1" && pwd) seq=$2 batch=$3 steps=$4
here=$(cd "$(dirname "$0")" && pwd)
root=${REF_ROOT:-${HALO_DATA_ROOT:+$HALO_DATA_ROOT/reference}}
root=${root:-$HOME/.cache/halo-reference}
data=$root/data/gpt-oss-20b-sft-ep2/s$seq
run=$root/gpt-oss-1gpu/$(basename "$tree")-s$seq-b$batch
mkdir -p "$run"
(cd "$here/.." && python scripts/benchmarks/reference/compare.py data gpt-oss-20b-sft-ep2 --seq "$seq")
sed -e "s|\${REF_SEQ}|$seq|; s|\${REF_BATCH}|$batch|; s|\${REF_STEPS}|$steps|" \
  -e "s|\${REF_DATA}|$data/halo|; s|\${REF_OUTPUT_DIR}|$run/output|" \
  "$here/gpt-oss-20b-lora-1gpu.yaml" > "$run/config.yaml"
cd "$tree"
PYTHONPATH=$tree REF_OUT=$run/record.json REF_CANON=$data/canonical.jsonl \
  python scripts/benchmarks/reference/recording.py scripts/training/sft.py "$run/config.yaml"
python -c 'import json, statistics, sys; r = json.load(open(sys.argv[1])); m = statistics.median(r["step_times_s"][7:]); p = r["peak_mem_allocated_gib"]; print(f"median step {m:.4f} s, peak {p:.1f} GiB")' "$run/record.json"
