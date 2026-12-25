#!/usr/bin/env python3
"""Run the unmodified Table 5 worker on Linux and stop only our child under memory pressure.

This uses observable MemAvailable/RSS, not a kernel-enforced limit. An allocation
between samples can still fail. Exit and failure observations are not timings.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time


def kib_field(path, key):
    for line in Path(path).read_text().splitlines():
        if line.startswith(key + ':'):
            return int(line.split()[1])
    raise ValueError(f'missing {key}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--upstream', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--available-floor-mib', type=int, default=1536)
    p.add_argument('--ouro-author-loader', action='store_true', help='Separate compatibility probe using the published Figure 7 loader')
    args = p.parse_args()
    if sys.platform != 'linux' or args.available_floor_mib < 1024:
        p.error('Linux and a safety reserve of at least 1024 MiB required')
    upstream = args.upstream.resolve(strict=True)
    script = upstream / 'paper-repro/scripts/bench_table5_compile.py'
    expected = 'db8672573a28bc7218a22150ae84e36bc5c8e388359328b028cc6e334c4c2ddd'
    if hashlib.sha256(script.read_bytes()).hexdigest() != expected:
        p.error('not the pinned Table 5 benchmark')
    from verify_snapshot import verify
    snap = verify(args.manifest, args.checkpoint)
    model = snap['model'].rsplit('/', 1)[1]
    if args.ouro_author_loader and model != 'Ouro-2.6B':
        p.error('the author loader is an Ouro-only compatibility probe')
    if model not in ('LFM2-2.6B', 'Zamba2-2.7B', 'Ouro-2.6B'):
        p.error('this recipe covers only the verified LFM2, Zamba2, and Ouro checkpoints')
    if model == 'Ouro-2.6B' and (snap['model'], snap['revision']) != (
            'ByteDance/Ouro-2.6B', '1ed04250da1a9936042725d302e81c8fa2ab5abd'):
        p.error('Ouro executes custom model code: use the audited pinned snapshot')
    output = args.output.resolve()
    if output == upstream or upstream in output.parents:
        p.error('place output outside the upstream tree')
    output.mkdir(mode=0o700)
    reserve = args.available_floor_mib * 1024
    weight_floor_kib = (2 * snap['weight_bytes'] + 1023) // 1024
    for arm in ('native', 'vllm'):
        for idx in range(3):
            available = kib_field('/proc/meminfo', 'MemAvailable')
            if available < weight_floor_kib + reserve:
                print(json.dumps({'model': model, 'target': arm, 'round': idx+1,
                                  'status': 'not_started_memory_preflight', 'available_kib': available,
                                  'estimated_fp32_weight_kib': weight_floor_kib,
                                  'reserve_kib': reserve}), flush=True)
                break
            stem = output / f'{arm}-{idx+1}'
            command = [sys.executable, str(script), '--worker', '--model', model, '--ckpt',
                       str(args.checkpoint.resolve()), '--target', arm, '--rounds', '3',
                       '--run-idx', str(idx), '--threads', '8', '--max-length', '16384']
            if model == 'Ouro-2.6B':
                command.append('--trust-remote-code')  # Hash-pinned local module files only; no loader shim.
            if args.ouro_author_loader:
                # The author loader adapts Transformers configuration/masks only. Keep the
                # original Table 5 capture/plan/emit code and its timed sections untouched.
                loader = '''import sys
from pathlib import Path
s = Path(sys.argv[1]); sys.path.insert(0, str(s.parent)); sys.argv = sys.argv[1:]
import torch
import bench_table5_compile as bench
from bench_fig7_ouro import _load_ouro_shimmed
def load(model_key, ckpt, trust_remote_code):
    assert model_key == 'Ouro-2.6B' and trust_remote_code
    m, cfg = _load_ouro_shimmed(ckpt, dtype=torch.float32, attn_implementation='eager')
    return m, int(cfg.vocab_size), False
bench._load_model = load
bench.main()
'''
                command[1:1] = ['-c', loader]
            floor, peak, stopped = available, 0, False
            with tempfile.TemporaryDirectory(dir=output) as cache, stem.with_suffix('.stdout').open('x') as stdout, stem.with_suffix('.stderr').open('x') as stderr:
                env = dict(os.environ, CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                           OMP_NUM_THREADS='8', MKL_NUM_THREADS='8', PYTHONPATH=str(upstream),
                           TORCHINDUCTOR_CACHE_DIR=cache + '/inductor', TRITON_CACHE_DIR=cache + '/triton')
                proc = subprocess.Popen(command, env=env, stdout=stdout, stderr=stderr, start_new_session=True)
                try:
                    while proc.poll() is None:
                        floor = min(floor, kib_field('/proc/meminfo', 'MemAvailable'))
                        try:
                            peak = max(peak, kib_field(f'/proc/{proc.pid}/status', 'VmHWM'))
                        except (FileNotFoundError, ProcessLookupError, ValueError):
                            pass
                        if floor < reserve:
                            stopped = True
                            break
                        time.sleep(.10)
                finally:
                    if proc.poll() is None:
                        try:
                            os.killpg(proc.pid, signal.SIGTERM)
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    proc.wait()
            results = [json.loads(line.split('=', 1)[1]) for line in stem.with_suffix('.stdout').read_text().splitlines()
                       if line.startswith('RESULT_JSON=')]
            ok = proc.returncode == 0 and not stopped and len(results) == 1 and results[0].get('ok') is True
            record = {'model': model, 'revision': snap['revision'], 'target': arm, 'round': idx+1,
                      'returncode': proc.returncode, 'accepted': ok, 'memory_guard_stopped': stopped,
                      'preflight_available_kib': available, 'sampled_min_available_kib': floor,
                      'sampled_peak_rss_kib': peak, 'reserve_kib': reserve,
                      'timing': results[0] if ok else None}
            with stem.with_suffix('.json').open('x') as receipt:
                json.dump(record, receipt, allow_nan=False, indent=2)
            print(json.dumps(record, allow_nan=False), flush=True)
            if not ok:
                break


if __name__ == '__main__':
    main()
