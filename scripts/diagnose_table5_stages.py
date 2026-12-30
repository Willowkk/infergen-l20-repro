#!/usr/bin/env python3
"""Supplemental CPU Table 5 breakdown: measure the export actually called by lower()."""
import argparse
from contextlib import redirect_stdout
from functools import wraps
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter

BASE = 'e2a69855bb0de3663abef45b182dbc20e01dac01'
SCRIPT_SHA = 'db8672573a28bc7218a22150ae84e36bc5c8e388359328b028cc6e334c4c2ddd'
MODELS = ('NanoGPT41', 'NanoGPT85')


def worker(upstream, model, round_index):
    sys.path[:0] = [str(upstream), str(upstream / 'paper-repro/scripts')]
    import bench_table5_compile as bench
    import infergen.acceleration.lowering.driver as driver
    import torch
    import transformers

    if (sys.platform != 'linux' or torch.__version__ != '2.14.0+cpu' or torch.cuda.is_available()
            or sys.version_info[:2] != (3, 12) or transformers.__version__ != '5.22.2'):
        raise RuntimeError('requires the designated CPU protocol and pinned software')
    torch.manual_seed(42)
    actual_export = driver.export_forward
    exports = []

    @wraps(actual_export)
    def observed_export(*args, **kwargs):
        started = perf_counter()
        try:
            return actual_export(*args, **kwargs)
        finally:
            exports.append(perf_counter() - started)

    log = io.StringIO()
    driver.export_forward = observed_export
    try:
        with redirect_stdout(log):
            bench._run_one(argparse.Namespace(model=model, ckpt=None, target='vllm', threads=8,
                           run_idx=round_index - 1, max_length=16384, trust_remote_code=False))
    finally:
        driver.export_forward = actual_export
        sys.stdout.write(log.getvalue())
    receipts = [json.loads(line.partition('=')[2]) for line in log.getvalue().splitlines()
                if line.startswith('RESULT_JSON=')]
    if len(receipts) != 1 or not receipts[0]['ok'] or not exports:
        raise RuntimeError('missing successful upstream timing or actual export')
    raw = receipts[0]
    if (raw['model'], raw['target'], raw['run'], raw['cap_s']) != (model, 'vllm', round_index-1, 0.0):
        raise RuntimeError('unexpected upstream stage instrumentation')
    export_seconds = sum(exports)
    if (not all(math.isfinite(v) and v > 0 for v in exports)
            or not 0 < export_seconds <= raw['lower_s'] + .000501
            or raw['render_validate_s'] > raw['emit_s'] + .001001):
        raise RuntimeError('invalid nested stage timings')
    return dict(model=model, round=round_index, versions=dict(python=sys.version.split()[0],
                torch=torch.__version__, transformers=transformers.__version__),
                upstream_reported=raw, actual_driver_export_calls=len(exports),
                actual_driver_export_s=exports, actual_driver_export_total_s=export_seconds)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('upstream', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--worker', nargs=2, metavar=('MODEL', 'ROUND'))
    a = p.parse_args()
    upstream = a.upstream.resolve(strict=True)
    src = upstream / 'paper-repro/scripts/bench_table5_compile.py'
    if hashlib.sha256(src.read_bytes()).hexdigest() != SCRIPT_SHA:
        p.error('unexpected upstream Table 5 source')
    if a.worker:
        model, r = a.worker
        if model not in MODELS or int(r) not in (1,2,3):
            p.error('unexpected diagnostic point')
        print('TABLE5_DIAGNOSTIC=' + json.dumps(worker(upstream, model, int(r)), allow_nan=False))
        return
    if not a.output or a.output.exists() or upstream in a.output.resolve().parents:
        p.error('provide a new output path outside the upstream tree')
    rows = []
    for model in MODELS:
        for r in range(1,4):
            with tempfile.TemporaryDirectory(prefix='table5-stage-') as tmp:
                env = dict(os.environ, CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1',
                           OMP_NUM_THREADS='8', MKL_NUM_THREADS='8',
                           TORCHINDUCTOR_CACHE_DIR=tmp+'/inductor', TRITON_CACHE_DIR=tmp+'/triton')
                proc = subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), str(upstream),
                                       '--worker', model, str(r)], env=env, text=True, capture_output=True, timeout=240)
                if proc.returncode:
                    sys.stderr.write(proc.stderr)
                    raise SystemExit(proc.returncode)
            match = [json.loads(line.partition('=')[2]) for line in proc.stdout.splitlines()
                     if line.startswith('TABLE5_DIAGNOSTIC=')]
            if len(match) != 1 or (match[0]['model'], match[0]['round']) != (model,r):
                raise RuntimeError('unexpected diagnostic worker receipt')
            rows.append(match[0])
            print(model, r, match[0]['actual_driver_export_total_s'], flush=True)
    payload = dict(source='independent_cpu_diagnostic', upstream_sha=BASE, benchmark_sha256=SCRIPT_SHA,
                   scope='NanoGPT seeded vLLM-codegen stage attribution; not replacement Table 5 totals',
                   threads=8, batch=1, prompt_tokens=16, seed=42, fresh_process_and_cache=True,
                   model_load_in_timing=False, rounds=rows,
                   limitations='Driver export is nested in lowering. It excludes surrounding preparation and other validation exports. Render/validate is nested in post-lowering emission. Timings must not be added across parent and child phases. This diagnostic cannot identify the cause of paper/author machine-SW differences.')
    with a.output.open('x') as f:
        json.dump(payload,f,indent=2,allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
