#!/usr/bin/env bash
# Install the isolated SGLang stack and register InferGen without contacting an index.
set -euo pipefail
umask 077
if (( $# != 5 )); then
  printf 'Usage: bash %s PYTHON3.12 NEW_VENV LOCK WHEELHOUSE VERIFIED_UPSTREAM_COPY\n' "$0" >&2
  exit 2
fi
python=$1
venv=$2
lock=$3
wheels=$4
upstream=$5
unset PYTHONPATH PYTHONHOME
export PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1
[[ ! -e "$venv" && -f "$lock" && -d "$wheels" && -f "$upstream/pyproject.toml" ]]
"$python" -c 'import platform, sys; assert sys.version_info[:2] == (3, 12) and sys.platform == "linux" and platform.machine() == "x86_64"'
printf 'INFERGEN_SGLANG_INSTALL=creating_isolated_venv\n'
"$python" -m venv "$venv"
"$venv/bin/python" -m pip install --no-index --no-cache-dir --find-links "$wheels" --only-binary=:all: --require-hashes -r "$lock"
# This source tree must be a disposable verified worktree or unpacked archive.
"$venv/bin/python" -m pip install --no-index --no-cache-dir --no-build-isolation --no-deps "$upstream"
"$venv/bin/python" -m pip check
"$venv/bin/python" - <<'PY'
import importlib.metadata as md
import json
import sys
import torch
import transformers
assert (torch.__version__,torch.version.cuda,transformers.__version__,md.version('sglang')) == ('2.14.1+cu130','13.0','5.19.0','0.5.23')
entries=[e.value for e in md.entry_points(group='sglang.srt.plugins') if e.name=='infergen']
assert entries==['infergen.backends.sglang:register'],entries
print('INFERGEN_SGLANG_INSTALL='+json.dumps(dict(python=sys.version.split()[0],torch=torch.__version__,cuda=torch.version.cuda,transformers=transformers.__version__,sglang=md.version('sglang'),plugin_metadata=True)),flush=True)
PY
