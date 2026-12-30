#!/usr/bin/env bash
# Wrapper for the fixed author's Figure 11(c–d) Transformers benchmark.
set -euo pipefail
[[ $# == 6 || $# == 7 ]] || { printf 'Usage: %s PYTHON UPSTREAM MODEL SNAPSHOT DATASETS OUTPUT_DIR [sharegpt|govreport]\n' "$0" >&2; exit 2; }
python=$1; upstream=$2; model=$3; snapshot=$4; datasets=$5; output=$6
workloads=${7:-sharegpt,govreport}
case "$model" in Qwen3-8B|LFM2-2.6B) ;; *) exit 2 ;; esac
case "$workloads" in sharegpt,govreport|sharegpt|govreport) ;; *) exit 2 ;; esac
export INFERGEN_DATASETS_DIR="$datasets" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
mkdir -- "$output"
printf '%s  %s\n' 1a5074614b4ca53ab88a32ee26fe851de59e02ff1ad699b3d24a22057487bf76 "$datasets/sharegpt.json" 359778bc1ca8f1ef0374f86b7fd434e2ce77513be5788be84f0cc744fe9aaa70 "$datasets/govreport.json" | sha256sum -c
for mode in native_hf infergen_hf; do
    timeout 2800 "$python" -u "$upstream/paper-repro/scripts/bench_fig11cd_engines.py" \
        --engine hf --mode "$mode" --model-label "$model" --ckpt "$snapshot" \
        --workloads "$workloads" --max-model-len 16384 --rounds 3 \
        --post-install-sdpa --out-json "$output/$mode.json"
    "$python" -u -c 'import json,sys; print("INFERGEN_FIG11_HF_ARM="+json.dumps(json.load(open(sys.argv[1]))),flush=True)' "$output/$mode.json"
done
