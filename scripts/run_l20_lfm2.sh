#!/usr/bin/env bash
# Isolated L20 launcher: LFM2-2.6B, pinned public GovReport, Table 1 at 512.
# Optional CUDA forward compatibility is scoped to this process and scratch only.
set -euo pipefail
umask 077
base=e2a69855bb0de3663abef45b182dbc20e01dac01
model_rev=36ed799f7024ef169ba92ffe184821835e15cc66
data_rev=4e21184e01ae8017e2c036e180fe5e541fef60a0
project=$(cd "$(dirname "$0")/.." && pwd -P)
work=${INFERGEN_RUN_DIR:?set INFERGEN_RUN_DIR to a new, absolute scratch directory}
[[ $work = /* && ! -e $work ]]
mkdir "$work"
trap 'r=$?; printf "INFERGEN_JOB_EXIT=%s\n" "$r"' EXIT
cd "$work"
printf '%s\n' 'INFERGEN_PHASE=hardware'
nvidia-smi --query-gpu=name,driver_version,memory.total,ecc.errors.uncorrected.volatile.total --format=csv
[[ $(nvidia-smi --query-gpu=name --format=csv,noheader) = 'NVIDIA L20' ]]
[[ $(nvidia-smi --query-gpu=ecc.errors.uncorrected.volatile.total --format=csv,noheader) = 0 ]]
df -h .
stage=${INFERGEN_ARTIFACT_STAGE:-}
if [[ -n $stage ]]; then
    [[ $stage = /* && -d $stage && -s $stage/requirements.lock ]]
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fi
fetch() {
    if [[ -n $stage ]]; then
        local source=$stage/$3
        [[ -s $source ]] || { printf 'Missing local artifact: %s\n' "$3" >&2; return 1; }
        ln -s "$source" "$3"
    else
        curl --fail --location --silent --show-error --retry 2 --connect-timeout 15 --max-time "$1" "$2" -o "$3"
    fi
}
verify() { printf '%s  %s\n' "$1" "$2" | sha256sum --check -; }
if [[ ${INFERGEN_ENABLE_CUDA_COMPAT:-0} = 1 ]]; then
    package=cuda-compat-13-0.deb
    fetch 150 'https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-compat-13-0_580.196.11-1ubuntu1_amd64.deb' "$package"
    verify a5be2f03bd67550f7264e6b44863c5252d3e9be82bbfefe504a73ee389990aa2 "$package"
    dpkg-deb -x "$package" compat
    compat_lib=$(dirname "$(find "$work/compat" -name libcuda.so.1 -print -quit)")
    [[ $compat_lib = "$work/compat/"* && -e $compat_lib/libcuda.so.1 ]]
    export LD_LIBRARY_PATH="$compat_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
printf '%s\n' 'INFERGEN_PHASE=isolated_environment'
if [[ -z ${INFERGEN_PYTHON312:-} && -n $stage ]]; then
    fetch 1 '' python312.tar.gz
    verify 482ab7e324d42b0701f9ae88a8a86e9591b84a9a89d69e91d760796474609aad python312.tar.gz
    tar -xf python312.tar.gz
    INFERGEN_PYTHON312=$work/python/bin/python3.12
fi
if [[ -z ${INFERGEN_PYTHON312:-} && ${INFERGEN_BUILD_PYTHON:-0} = 1 ]]; then
    printf '%s\n' 'INFERGEN_PHASE=build_python_3_12_12'
    fetch 360 https://www.python.org/ftp/python/3.12.12/Python-3.12.12.tar.xz python-src.tar.xz
    verify fb85a13414b028c49ba18bbd523c2d055a30b56b18b92ce454ea2c51edc656c4 python-src.tar.xz
    tar -xf python-src.tar.xz
    printf '%s\n' 'INFERGEN_PHASE=build_local_sqlite'
    fetch 120 https://www.sqlite.org/2026/sqlite-autoconf-3510300.tar.gz sqlite-src.tar.gz
    verify 81f5be397049b0cae1b167f2225af7646fc0f82e4a9b3c48c9ea3a533e21d77a sqlite-src.tar.gz
    tar -xf sqlite-src.tar.gz
    sqlite="$work/sqlite-autoconf-3510300"
    cc -O2 -fPIC -DSQLITE_ENABLE_COLUMN_METADATA -c "$sqlite/sqlite3.c" -o "$sqlite/sqlite3.o"
    ar rcs "$sqlite/libsqlite3.a" "$sqlite/sqlite3.o"
    export LIBSQLITE3_CFLAGS="-I$sqlite" LIBSQLITE3_LIBS="$sqlite/libsqlite3.a -ldl -lm -lpthread"
    (
        cd Python-3.12.12
        ./configure --prefix="$work/python-built" --with-ensurepip=install
        make -j 8
        make install
    ) > python-build.log 2>&1 || { tail -30 python-build.log; exit 1; }
    INFERGEN_PYTHON312=$work/python-built/bin/python3.12
    "$INFERGEN_PYTHON312" -c 'import ssl, sqlite3, lzma, zlib, ctypes, ensurepip'
fi
if [[ -z ${INFERGEN_PYTHON312:-} ]]; then
    # The default resumable transfer is for a pinned GitHub release whose digest is verified below.
    python_url=${INFERGEN_PYTHON_ARCHIVE_URL:-https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.12.16%2B20261215-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz}
    for attempt in 1 2 3 4; do
        curl -fLsS -C - --connect-timeout 20 --max-time 210 "$python_url" -o python312.tar.gz || true
        if verify 482ab7e324d42b0701f9ae88a8a86e9591b84a9a89d69e91d760796474609aad python312.tar.gz; then break; fi
    done
    verify 482ab7e324d42b0701f9ae88a8a86e9591b84a9a89d69e91d760796474609aad python312.tar.gz
    tar -xf python312.tar.gz
    INFERGEN_PYTHON312=$work/python/bin/python3.12
fi
"$INFERGEN_PYTHON312" -m venv "$work/venv"
PY=$work/venv/bin/python
"$PY" --version
export PIP_CACHE_DIR="$work/pip-cache" TORCHINDUCTOR_CACHE_DIR="$work/inductor" TRITON_CACHE_DIR="$work/triton"
if [[ -n $stage ]]; then
    "$PY" -c 'import ssl, sqlite3, lzma, zlib, ctypes, ensurepip'
    timeout 980 "$PY" -m pip install --no-index --find-links "$stage/wheels" --require-hashes -r "$stage/requirements.lock"
else
    timeout 980 "$PY" -m pip install --timeout 60 --retries 2 --extra-index-url https://download.pytorch.org/whl/cu130 \
        'torch==2.14.0+cu130' 'transformers==5.22.2' 'vllm==0.34.0' 'pyarrow'
fi
if [[ -n ${INFERGEN_UPSTREAM_TAR:-} ]]; then
    tar_path=$INFERGEN_UPSTREAM_TAR
else
    fetch 75 "https://codeload.github.com/Sunt-ing/InferGen/tar.gz/$base" upstream.tar.gz
    tar_path=$work/upstream.tar.gz
fi
upstream_sha256=2d1cc7f12c913c7e93d958e808f4ead2588bd3a6dc3ea92dc11e1792477218e0
verify "$upstream_sha256" "$tar_path"
mkdir upstream
tar -xf "$tar_path" --strip-components=1 -C upstream
export INFERGEN_VERIFIED_UPSTREAM_ARCHIVE="$tar_path"
if [[ -n $stage ]]; then
    PIP_NO_INDEX=1 "$PY" -m pip install --no-deps --no-build-isolation -e "$work/upstream"
else
    "$PY" -m pip install --no-deps -e "$work/upstream"
fi
"$PY" -m pip check
"$PY" -m pip list --format=json > dependencies.json
"$PY" "$project/scripts/gpu_smoke.py" --gpus 1 --extensions
printf '%s\n' 'INFERGEN_PHASE=pinned_inputs'
mkdir weights datasets
model_url="https://huggingface.co/LiquidAI/LFM2-2.6B/resolve/$model_rev"
for file in config.json generation_config.json tokenizer.json tokenizer_config.json special_tokens_map.json chat_template.jinja; do
    fetch 120 "$model_url/$file" "weights/$file"
done
fetch 1200 "$model_url/model.safetensors" weights/model.safetensors
verify 15ee648709c5d878c254882ae9539ea8c7b2ea8b863a686b60a7feb76a117b5b weights/model.safetensors
fetch 180 "https://huggingface.co/datasets/ccdv/govreport-summarization/resolve/$data_rev/document/test-00000-of-00001.parquet" govreport.parquet
verify d4f4fa6f96f2cb43ffcdbf5e1d39d2ce1ebff5314d0a92413211103aae3d5957 govreport.parquet
"$PY" - <<'PY'
import json
from pathlib import Path
import pyarrow.parquet as parquet
rows = parquet.read_table('govreport.parquet', columns=['report']).column('report').to_pylist()
rows = [s for s in rows if s and len(s) >= 1000][:128]
assert len(rows) == 128
Path('datasets/govreport.json').write_text(json.dumps(rows, ensure_ascii=False) + '\n', encoding='utf-8')
PY
printf '%s\n' 'INFERGEN_PHASE=minimal_native_request'
"$PY" "$project/scripts/gpu_smoke.py" --gpus 1 --model "$work/weights"
printf '%s\n' 'INFERGEN_PHASE=table1_fig8ab_lfm2_512'
"$PY" "$project/scripts/run_table1.py" --upstream "$work/upstream" --ckpt "$work/weights" --revision "$model_rev" \
    --snapshot-manifest "$project/configs/lfm2-2.6b-snapshot.json" \
    --model LFM2-2.6B --datasets "$work/datasets" --length 512 --out "$work/table1-lfm2-512.json"
