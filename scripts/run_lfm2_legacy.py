#!/usr/bin/env python3
"""Pinned Table 1 protocol on an older environment. Not the target software run."""
import argparse
import dataclasses
import functools
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import sys
from datetime import datetime, timezone

BASE = 'e2a69855bb0de3663abef45b182dbc20e01dac01'
MODEL = '15ee648709c5d878c254882ae9539ea8c7b2ea8b863a686b60a7feb76a117b5b'
DATA = 'd4f4fa6f96f2cb43ffcdbf5e1d39d2ce1ebff5314d0a92413211103aae3d5957'
ARCHIVE = '2d1cc7f12c913c7e93d958e808f4ead2588bd3a6dc3ea92dc11e1792477218e0'


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for x in ('upstream', 'archive', 'weights', 'parquet', 'output'):
        cli.add_argument(x, type=Path)
    cli.add_argument('--incremental-only', action='store_true')
    cli.add_argument('--length', type=int, choices=(512, 2048, 8192), default=512)
    cli.add_argument('--require-three-rounds', action='store_true',
                     help='Remove only the early break after a first recompute round longer than 200 seconds')
    a = cli.parse_args()
    assert sha(a.archive) == ARCHIVE
    assert sha(a.weights/'model.safetensors') == MODEL and sha(a.parquet) == DATA
    import tarfile
    with tarfile.open(a.archive) as tf:
        for m in tf:
            if not m.isfile() or '/paper-repro/results/' in m.name:
                continue
            assert sha(a.upstream / m.name.split('/', 1)[1]) == hashlib.sha256(tf.extractfile(m).read()).hexdigest(), m.name
    a.output.mkdir()
    os.environ['INFERGEN_DATASETS_DIR'] = str(a.output.resolve())
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TORCHINDUCTOR_CACHE_DIR'] = str(a.output.resolve()/'inductor')
    sys.path[:0] = [str(a.upstream.resolve()), str(a.upstream.resolve()/'paper-repro/scripts')]
    if sys.version_info[:2] == (3, 11):
        original = dataclasses.make_dataclass

        @functools.wraps(original)
        def make_dataclass(*args, module=None, **kwargs):
            item = original(*args, **kwargs)
            if module is not None:
                item.__module__ = module
            return item

        dataclasses.make_dataclass = make_dataclass
    import torch
    import transformers
    from pyarrow import parquet
    if a.require_three_rounds:
        # The entire tree was checked above. Change only the early break in
        # a process-local module; no source file or timed operations change.
        import types
        script = a.upstream.resolve() / 'paper-repro/scripts/bench_table1_fig8.py'
        source = script.read_text()
        early_stop = '                    if wall > 200.0 and r == 0:\n                        break\n'
        if source.count(early_stop) != 1:
            raise ValueError('unexpected upstream recompute early-stop code')
        module = types.ModuleType('infergen_table1_three_rounds')
        module.__file__ = str(script)
        exec(compile(source.replace(early_stop, ''), str(script), 'exec'), module.__dict__)
        bench_table1_and_fig8ab = module.bench_table1_and_fig8ab
    else:
        from bench_table1_fig8 import bench_table1_and_fig8ab
    assert torch.cuda.device_count() == 1 and 'L20' in torch.cuda.get_device_name()
    rows = parquet.read_table(a.parquet, columns=['report']).column('report').to_pylist()
    data = a.output/'govreport.json'
    prompts = [r for r in rows if r and len(r) >= 1000][:128]
    assert len(prompts) == 128
    data.write_text(json.dumps(prompts, ensure_ascii=False)+'\n')
    start = datetime.now(timezone.utc).isoformat()
    torch.cuda.reset_peak_memory_stats()
    length = str(a.length)
    r = bench_table1_and_fig8ab(str(a.weights.resolve()), 'LFM2-2.6B', [a.length], 3, skip_recompute=a.incremental_only)
    counts = {k: len(r[k].get(length, {}).get('round_latency_s', [])) for k in ('recompute_torch_compile','infergen_incremental_native')}
    ratio = None if not min(counts.values()) else statistics.median(r['recompute_torch_compile'][length]['round_latency_s'])/statistics.median(r['infergen_incremental_native'][length]['round_latency_s'])
    requested_arms = ('infergen_incremental_native',) if a.incremental_only else tuple(counts)
    p = dict(source='independent_measurement', kind='legacy_stack_table1_protocol', upstream_sha=BASE,
             requested_rounds_per_arm=3, upstream_early_stop_disabled=a.require_three_rounds,
             strict_three_rounds_passed=all(counts[k] == 3 for k in requested_arms),
             model_sha256=MODEL, data_sha256=DATA, input_json_sha256=sha(data), torch=torch.__version__, cuda=torch.version.cuda,
             transformers=transformers.__version__, python=sys.version.split()[0], gpu=torch.cuda.get_device_name(),
             inputs={'requests':8,'prompt_tokens':a.length,'output_tokens':128,'batch':1,'dtype':'BF16'},
             rounds=counts, paired_ratio=ratio, reference_result=r, started_utc=start, finished_utc=datetime.now(timezone.utc).isoformat(),
             allocator_peak_bytes=torch.cuda.max_memory_allocated(), upstream_allows_unverified_numerics=True)
    with (a.output/'receipt.json').open('x') as f:
        json.dump(p, f, indent=2, allow_nan=False)
    print('INFERGEN_COMPAT_TABLE1_RECEIPT='+json.dumps(p, allow_nan=False), flush=True)
    if a.require_three_rounds and not p['strict_three_rounds_passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
