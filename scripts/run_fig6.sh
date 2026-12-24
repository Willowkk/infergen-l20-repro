#!/usr/bin/env bash
# Run one Figure 6 model comparison in one GPU allocation; outputs are private until reviewed.
set -euo pipefail
umask 077
[[ $# == 6 ]] || { printf 'usage: %s UPSTREAM PYTHON MODEL_LABEL SNAPSHOT DATASETS NEW_RUN_DIRECTORY\n' "$0" >&2; exit 2; }
root=$(cd "$(dirname "$0")/.." && pwd -P)
up=$(cd "$1" && pwd -P); py=$2; model=$3; ckpt=$(cd "$4" && pwd -P)
export INFERGEN_DATASETS_DIR; INFERGEN_DATASETS_DIR=$(cd "$5" && pwd -P)
out=$(cd "$(dirname "$6")" && pwd -P)/$(basename "$6")
case "$out/" in "$up/"*) exit 2;; esac
[[ $(git -C "$up" rev-parse HEAD) = e2a69855bb0de3663abef45b182dbc20e01dac01 ]]
[[ -z $(git -C "$up" status --porcelain --untracked-files=no) && -s "$ckpt/config.json" ]]
case "$model" in
    Qwen3-30B-A3B) tp=4;;
    Qwen3-8B|Qwen3.5-4B|Zamba2-2.7B|LFM2-2.6B|Gemma3n-E2B) tp=1;;
    *) printf 'Model is not in the six-model Fig. 6 set\n' >&2; exit 2;;
esac
mkdir "$out"
if [[ $tp = 4 ]]; then
    "$py" -m torch.distributed.run --standalone --nproc_per_node=4 "$root/scripts/gpu_smoke.py" --gpus 4 --extensions > "$out/health.log" 2>&1
else
    "$py" "$root/scripts/gpu_smoke.py" --gpus 1 --extensions > "$out/health.log" 2>&1
fi
sha256sum "$INFERGEN_DATASETS_DIR"/sharegpt.json "$INFERGEN_DATASETS_DIR"/humaneval.json "$INFERGEN_DATASETS_DIR"/govreport.json > "$out/input-sha256.txt"
"$py" -m pip freeze > "$out/pip-freeze.txt"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$out/hardware.csv"
opts=(--mode both --model-label "$model" --ckpt "$ckpt" --tp "$tp" --workloads sharegpt,humaneval,govreport
    --max-model-len 16384 --max-num-batched-tokens 8192 --max-num-seqs 128 --gpu-memory-utilization 0.90
    --rounds 3 --out-json "$out/fig6.json" --emit-dir "$out/emitted")
printf '%q ' "$py" "$up/paper-repro/scripts/bench_fig6_vllm.py" "${opts[@]}" > "$out/command.txt"
if ! "$py" "$up/paper-repro/scripts/bench_fig6_vllm.py" "${opts[@]}" > "$out/fig6.log" 2>&1; then
    printf 'Benchmark failed; review the first actionable error in the private log.\n' >&2
    exit 1
fi
"$py" - "$out/fig6.json" <<'PY'
import json,sys
from pathlib import Path
p=json.loads(Path(sys.argv[1]).read_text()); names={'sharegpt','humaneval','govreport'}
for side in ('native_vllm','infergen_vllm'):
    assert set(p[side]['workloads']) == names
    for val in p[side]['workloads'].values():
        assert len(val['round_out_tokens']) >= 3 and len(val['round_wall_s']) >= 3
        assert min(val['round_wall_s'])>0 and min(val['round_out_tokens'])>0
assert set(p['greedy_agreement']) == names
PY
