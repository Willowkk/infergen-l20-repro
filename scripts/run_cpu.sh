#!/usr/bin/env bash
# Run independently from a clean copy of the pinned upstream tree.
set -euo pipefail
umask 077
[[ $# == 3 ]] || { printf 'usage: %s UPSTREAM PYTHON NEW_RUN_DIRECTORY\n' "$0" >&2; exit 2; }
base=e2a69855bb0de3663abef45b182dbc20e01dac01
up=$(cd "$1" && pwd -P)
py=$2
out=$(cd "$(dirname "$3")" && pwd -P)/$(basename "$3")
[[ $py = /* && -x $py ]]
case "$out/" in "$up/"*) printf 'Results must be outside the upstream tree\n' >&2; exit 2;; esac
[[ $(git -C "$up" rev-parse HEAD) == "$base" ]]
[[ -z $(git -C "$up" status --porcelain --untracked-files=no) ]]
mkdir "$out"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
cd "$up"
printf '%s\n' "$base" > "$out/upstream-sha.txt"
"$py" -m pip freeze > "$out/pip-freeze.txt"
"$py" -c 'import platform,torch,transformers; print(platform.python_version(),torch.__version__,transformers.__version__)' > "$out/versions.txt"
/usr/bin/env date -u +%FT%TZ > "$out/started.txt"
printf 'case\tstart_utc\tend_utc\texit_code\n' > "$out/status.tsv"
run() {
    local id=$1 start stop rc=0
    shift
    start=$(date -u +%FT%TZ)
    printf '%q ' "$@" > "$out/$id.command"; printf '\n' >> "$out/$id.command"
    if [[ -x /usr/bin/time && $(uname -s) == Linux ]]; then
        /usr/bin/time -v -o "$out/$id.resource" "$@" > "$out/$id.log" 2>&1 || rc=$?
    else
        "$@" > "$out/$id.log" 2>&1 || rc=$?
    fi
    stop=$(date -u +%FT%TZ)
    printf '%s\t%s\t%s\t%s\n' "$id" "$start" "$stop" "$rc" >> "$out/status.tsv"
    printf '%s exit=%s\n' "$id" "$rc"
}
run native_rt "$py" -c 'import infergen.runtime._native_rt as rt; print(rt.__file__)'
run running_example "$py" examples/running_example.py
run paper_ablations_cpu "$py" examples/paper_ablations_cpu.py
run state_table "$py" tests/state_table.py --check
run structural_gate "$py" checks/run_checks.py
run no_arch_dispatch "$py" tests/no_arch_dispatch.py
run cpu_regression "$py" tests/regression.py --cheap 30 --jobs 2
run sec74 "$py" paper-repro/scripts/audit_sec74_sample.py --out-json "$out/sec74.json"
for model in NanoGPT41 NanoGPT85; do
    run "$model" "$py" paper-repro/scripts/bench_table5_compile.py --model "$model" --target both \
        --rounds 3 --threads 8 --out-json "$out/$model.json"
done
/usr/bin/env date -u +%FT%TZ > "$out/finished.txt"
# This verifies process status only; benchmark JSON may itself report failed/skipped cases.
if ! awk -F '\t' 'NR>1 && $4!=0 {failed=1} END {exit failed}' "$out/status.tsv"; then exit 1; fi
