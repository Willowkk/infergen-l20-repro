#!/usr/bin/env bash
# Run the single-L20 target-stack gate and one Table 1 length from verified local inputs.
set -euo pipefail
umask 077
[[ $# == 5 ]] || { printf 'usage: %s UPSTREAM_ARCHIVE SNAPSHOT DATASETS NEW_RUN_DIR LENGTH\n' "$0" >&2; exit 2; }
root=$(cd "$(dirname "$0")/.." && pwd -P)
archive=$(realpath "$1"); ckpt=$(realpath "$2"); data=$(realpath "$3"); out=$(realpath -m "$4"); length=$5
case "$length" in 512|2048|8192) ;; *) exit 2;; esac
py=${INFERGEN_PYTHON:-python3}
[[ ! -e "$out" ]]
mkdir "$out"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCHINDUCTOR_CACHE_DIR="$out/inductor" TRITON_CACHE_DIR="$out/triton"
export INFERGEN_VERIFIED_UPSTREAM_ARCHIVE="$archive"
verify() { printf '%s  %s\n' "$1" "$2" | sha256sum --check -; }
printf 'INFERGEN_PHASE=target_runtime\n'
"$py" -m pip check
"$py" -m pip freeze > "$out/pip-freeze.txt"
nvidia-smi --query-gpu=name,driver_version,memory.total,ecc.errors.uncorrected.volatile.total --format=csv > "$out/hardware.csv"
[[ $(nvidia-smi --query-gpu=ecc.errors.uncorrected.volatile.total --format=csv,noheader) = 0 ]]
"$py" "$root/scripts/gpu_smoke.py" --gpus 1 --target-stack --extensions
printf 'INFERGEN_PHASE=target_inputs\n'
verify 2d1cc7f12c913c7e93d958e808f4ead2588bd3a6dc3ea92dc11e1792477218e0 "$archive"
verify 359778bc1ca8f1ef0374f86b7fd434e2ce77513be5788be84f0cc744fe9aaa70 "$data/govreport.json"
verify 15ee648709c5d878c254882ae9539ea8c7b2ea8b863a686b60a7feb76a117b5b "$ckpt/model.safetensors"
(cd "$ckpt"; sha256sum -c <<'SHA'
68695d4ae8c0db817eec056380741d3e74886c7be310168dfa1f07592653e517  config.json
93a20028b6fb1f83d8ab33bcad0dd3878f74975dd4881e5435bc6d5dd21915bc  generation_config.json
89f0c8a6a1a96dd707d2efd06d815aa86123aaaad8328dda13188fcad6e25592  tokenizer.json
fba7b5447d7a7522e4f3c3ac55f95154c7ff2fe305b4bab16c21f7e912ceb8d5  tokenizer_config.json
742aefe2b7dec496e8caffdba03a75d0c1a9925d53bd3f3e0d388c96b591b6f4  special_tokens_map.json
5504d163d879bfb6fd4135b7fa3d56768b2e69dd718338f7b146750289f46ab0  chat_template.jinja
SHA
)
mkdir "$out/upstream"
tar -xf "$archive" --strip-components=1 -C "$out/upstream"
export PYTHONPATH="$out/upstream${PYTHONPATH:+:$PYTHONPATH}"
printf 'INFERGEN_PHASE=target_native_vllm_request\n'
"$py" "$root/scripts/gpu_smoke.py" --gpus 1 --target-stack --model "$ckpt"
printf 'INFERGEN_PHASE=target_table1\n'
"$py" "$root/scripts/run_table1.py" --upstream "$out/upstream" --ckpt "$ckpt" \
    --revision 36ed799f7024ef169ba92ffe184821835e15cc66 --model LFM2-2.6B \
    --snapshot-manifest "$root/configs/lfm2-2.6b-snapshot.json" \
    --datasets "$data" --length "$length" --out "$out/table1.json"
