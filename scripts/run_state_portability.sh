#!/usr/bin/env bash
# Invoke one upstream state ablation or portability arm on an allocated L20.
# Read every emitted receipt; process exit 0 does not mean every comparison is valid.
set -euo pipefail
umask 077
[[ $# -ge 6 ]] || { printf 'usage: %s CASE UPSTREAM PYTHON CHECKPOINT DATASETS NEW_RUN_DIRECTORY [ARGS...]\n' "$0" >&2; exit 2; }
case_id=$1
base=e2a69855bb0de3663abef45b182dbc20e01dac01
up=$(cd "$2" && pwd -P); py=$3
ckpt=$(cd "$4" && pwd -P)
export INFERGEN_DATASETS_DIR; INFERGEN_DATASETS_DIR=$(cd "$5" && pwd -P)
output=$(cd "$(dirname "$6")" && pwd -P)/$(basename "$6")
shift 6
[[ $(git -C "$up" rev-parse HEAD) = "$base" && -z $(git -C "$up" status --porcelain --untracked-files=no) ]]
case "$output/" in "$up/"*) exit 2;; esac
[[ -s $ckpt/config.json && $(nvidia-smi --query-gpu=name --format=csv,noheader) = 'NVIDIA L20' ]]
case "$case_id" in
    fig9)
        [[ $# == 1 ]]; script=bench_fig9_cow.py; opts=(--model-label "$1" --max-new-tokens 128)
        "$py" -c 'import infergen.runtime._native_rt'
        ;;
    fig10ab) [[ $# == 0 ]]; script=bench_fig10ab_gemma3n.py; opts=(--rounds 3);;
    fig11-sglang|fig11-transformers)
        [[ $# == 2 && ( $2 = native || $2 = infergen ) ]]; script=bench_fig11cd_engines.py
        # For SGLang, pass the interpreter in its separately resolved environment.
        engine=sglang; [[ $case_id != fig11-transformers ]] || engine=hf
        opts=(--engine "$engine" --model-label "$1" --mode "${2}_${engine}" --workloads sharegpt,govreport --rounds 3)
        if [[ $case_id = fig11-transformers && $2 = infergen ]]; then opts+=(--post-install-sdpa); fi
        ;;
    *) printf 'Unknown case: %s\n' "$case_id" >&2; exit 2;;
esac
mkdir "$output"
sha256sum "$INFERGEN_DATASETS_DIR"/*.json > "$output/input-sha256.txt"
"$py" -m pip freeze > "$output/pip-freeze.txt"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$output/hardware.csv"
date -u +%FT%TZ > "$output/started.txt"
cmd=("$py" "$up/paper-repro/scripts/$script" --ckpt "$ckpt" "${opts[@]}" --out-json "$output/result.json")
printf '%q ' "${cmd[@]}" > "$output/command.txt"; printf '\n' >> "$output/command.txt"
rc=0; "${cmd[@]}" > "$output/benchmark.log" 2>&1 || rc=$?
printf '%s\n' "$rc" > "$output/exit-code.txt"
date -u +%FT%TZ > "$output/finished.txt"
((rc == 0)) && test -s "$output/result.json"
