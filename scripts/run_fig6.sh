#!/usr/bin/env bash
# Run one Figure 6 model comparison in one GPU allocation; outputs are private until reviewed.
set -euo pipefail
umask 077
[[ $# == 6 || $# == 7 ]] || { printf 'usage: %s UPSTREAM PYTHON MODEL_LABEL SNAPSHOT DATASETS NEW_RUN_DIRECTORY [WORKLOAD]\n' "$0" >&2; exit 2; }
workloads=${7:-sharegpt,humaneval,govreport}
case "$workloads" in sharegpt,humaneval,govreport|sharegpt|humaneval|govreport) ;; *) printf 'Unknown Figure 6 workload\n' >&2; exit 2;; esac
root=$(cd "$(dirname "$0")/.." && pwd -P)
up=$(cd "$1" && pwd -P); py=$2; model=$3; ckpt=$(cd "$4" && pwd -P)
export INFERGEN_DATASETS_DIR; INFERGEN_DATASETS_DIR=$(cd "$5" && pwd -P)
out=$(cd "$(dirname "$6")" && pwd -P)/$(basename "$6")
case "$out/" in "$up/"*) exit 2;; esac
[[ $(git -C "$up" rev-parse HEAD) = e2a69855bb0de3663abef45b182dbc20e01dac01 ]]
[[ -z $(git -C "$up" status --porcelain --untracked-files=no) && -s "$ckpt/config.json" ]]
context=16384
model_flags=()
extra_ckpt_keys=0
case "$model" in
    Qwen3-30B-A3B) tp=4; manifest=qwen3-30b-a3b;;
    Qwen3-8B) tp=1; manifest=qwen3-8b;;
    Qwen3.5-4B)
        tp=1; manifest=qwen3.5-4b
        # Opt in only to the published text-only vs. multimodal protocol. This is
        # an architecture-path comparison, not a like-for-like kernel ablation.
        [[ ${INFERGEN_QWEN35_AUTHOR_PROTOCOL:-0} = 1 ]] || {
            printf 'Qwen3.5 Figure 6 requires explicit INFERGEN_QWEN35_AUTHOR_PROTOCOL=1 (text-only generated arm).\n' >&2
            exit 2
        }
        extra_ckpt_keys=312
        model_flags=(--ignore-extra-ckpt-keys --strip-mrope);;
    Zamba2-2.7B) tp=1; manifest=zamba2-2.7b; context=4096;;
    LFM2-2.6B) tp=1; manifest=lfm2-2.6b;;
    Gemma3n-E2B)
        tp=1; manifest=gemma3n-e2b
        [[ ${INFERGEN_GEMMA3N_AUTHOR_PROTOCOL:-0} = 1 ]] || {
            printf 'Gemma3n Figure 6 requires explicit INFERGEN_GEMMA3N_AUTHOR_PROTOCOL=1 (audited shared-KV keys).\n' >&2
            exit 2
        }
        extra_ckpt_keys=30
        model_flags=(--ignore-extra-ckpt-keys);;
    *) printf 'Model is not in the six-model Fig. 6 set\n' >&2; exit 2;;
esac
mkdir "$out"
"$py" "$root/scripts/verify_snapshot.py" "$root/configs/$manifest-snapshot.json" "$ckpt" > "$out/snapshot.json"
(
    cd "$INFERGEN_DATASETS_DIR"
    sha256sum -c <(printf '%s\n' \
      '1a5074614b4ca53ab88a32ee26fe851de59e02ff1ad699b3d24a22057487bf76  sharegpt.json' \
      '139c8f52892ef7f67eb4da72fccca4cbd960c8a5e270fdfbbdd896d880c45b62  humaneval.json' \
      '359778bc1ca8f1ef0374f86b7fd434e2ce77513be5788be84f0cc744fe9aaa70  govreport.json' | \
      awk -v chosen=",$workloads," ' { split($2, fields, /[.]/); if (index(chosen, "," fields[1] ",")) print } ')
) > "$out/input-sha256.txt"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# Keep program exits distinct from scheduler exits and make local inputs auditable.
date -u +%FT%TZ > "$out/started-utc.txt"
trap 'rc=$?; date -u +%FT%TZ > "$out/finished-utc.txt"; printf "%s\n" "$rc" > "$out/exit-code.txt"' EXIT
if [[ $tp = 4 ]]; then
    "$py" -m torch.distributed.run --standalone --nproc_per_node=4 "$root/scripts/gpu_smoke.py" --gpus 4 --target-stack --extensions --collective-mib 32 > "$out/health.log" 2>&1
else
    "$py" "$root/scripts/gpu_smoke.py" --gpus 1 --target-stack --extensions > "$out/health.log" 2>&1
fi
"$py" -m pip freeze > "$out/pip-freeze.txt"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$out/hardware.csv"
"$py" "$root/scripts/vllm_model_smoke.py" "$ckpt" --tp "$tp" > "$out/native-smoke.log" 2>&1
source_tree="$out/source"
mkdir "$source_tree"
git -C "$up" archive HEAD | tar -xf - -C "$source_tree"
patch -d "$source_tree" -p1 < "$root/patches/fig6-keep-arms-and-check-reset.patch" > "$out/patch.log"
if [[ $model = Gemma3n-E2B ]]; then
    # Only unwrap proven identity splits. Retain all other FX getitem expressions.
    guard="$root/patches/structured-getitem-nonsplit-guard.patch"
    sha256sum "$guard" > "$out/structured-getitem-guard.sha256"
    patch -d "$source_tree" -p1 < "$guard" >> "$out/patch.log"
fi
export PYTHONPATH="$source_tree:$source_tree/paper-repro/scripts${PYTHONPATH:+:$PYTHONPATH}"
export INFERGEN_KEEP_FIG6_ARMS=1
arch="InferGen${model//[^[:alnum:]]/}"
"$py" - "$ckpt" "$out/smoke-emitted" "$arch" "$context" "$extra_ckpt_keys" "$root/results/cpu-gemma3n-fig6-keys-01.json" > "$out/generated-emission.log" 2>&1 <<'PY'
import json
from pathlib import Path
import sys
from bench_fig6_vllm import _emit_infergen_model
ckpt, output, arch, context, extra, audit = sys.argv[1:]
n = int(extra)
if n == 30:
    from transformers import AutoConfig, AutoModelForCausalLM
    import torch
    cfg = AutoConfig.from_pretrained(ckpt, local_files_only=True)
    with torch.device('meta'):
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation='eager').eval()
    keys = set(model.state_dict())
    wm = json.loads(Path(ckpt, 'model.safetensors.index.json').read_text())['weight_map']
    extras = sorted(k for k in wm if k not in keys and k.replace('model.language_model.', 'model.', 1) not in keys
                    and ('model.language_model.' + k[len('model.'):] if k.startswith('model.') else k) not in keys)
    if extras != json.loads(Path(audit).read_text())['extra_key_names']:
        raise RuntimeError('Gemma3n worker extra-key set differs from the independent audited shared-KV keys')
    del model
r = _emit_infergen_model(ckpt, Path(output), arch, int(context), True, False, ignore_extra_ckpt_keys=bool(n))
if r[2] != n:
    raise RuntimeError(f'expected {n} explicitly permitted excluded checkpoint keys, got {r[2]}')
print(r, flush=True)
PY
smoke_flags=()
if [[ $model = Qwen3.5-4B ]]; then smoke_flags=(--strip-mrope); fi
PYTHONPATH="$out/smoke-emitted:$PYTHONPATH" "$py" "$root/scripts/vllm_model_smoke.py" "$ckpt" --tp "$tp" --generated-arch "$arch" "${smoke_flags[@]+${smoke_flags[@]}}" > "$out/generated-smoke.log" 2>&1
bench="$source_tree/paper-repro/scripts/bench_fig6_vllm.py"
opts=(--mode both --model-label "$model" --ckpt "$ckpt" --tp "$tp" --workloads "$workloads"
    --max-model-len "$context" --max-num-batched-tokens 8192 --max-num-seqs 128 --gpu-memory-utilization 0.90
    --rounds 3 --out-json "$out/fig6.json" --emit-dir "$out/emitted" "${model_flags[@]+${model_flags[@]}}")
printf '%q ' "$py" "$bench" "${opts[@]}" > "$out/command.txt"
if ! "$py" "$bench" "${opts[@]}" > "$out/fig6.log" 2>&1; then
    printf 'Benchmark failed; review the first actionable error in the private log.\n' >&2
    exit 1
fi
"$py" - "$out/fig6.json" "$workloads" "$extra_ckpt_keys" <<'PY'
import json,sys
from pathlib import Path
p=json.loads(Path(sys.argv[1]).read_text()); names=set(sys.argv[2].split(','))
assert p['infergen_vllm']['required_unused_checkpoint_keys_count'] == int(sys.argv[3])
for side in ('native_vllm','infergen_vllm'):
    assert set(p[side]['workloads']) == names
    for val in p[side]['workloads'].values():
        assert len(val['round_out_tokens']) >= 3 and len(val['round_wall_s']) >= 3
        assert min(val['round_wall_s'])>0 and min(val['round_out_tokens'])>0
assert set(p['greedy_agreement']) == names
PY
