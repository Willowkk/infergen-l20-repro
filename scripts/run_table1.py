#!/usr/bin/env python3
"""Run the pinned upstream Table 1 / Fig. 8a–b path without the unrelated 8c–d run."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

BASE = 'e2a69855bb0de3663abef45b182dbc20e01dac01'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--upstream', required=True, type=Path)
    p.add_argument('--ckpt', required=True, type=Path)
    p.add_argument('--revision', required=True)
    p.add_argument('--model', choices=['Qwen3-8B', 'LFM2-2.6B'], required=True)
    p.add_argument('--datasets', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--length', type=int, choices=[512, 2048, 8192], required=True)
    a = p.parse_args()
    upstream = a.upstream.resolve(strict=True)
    out = a.out.resolve()
    assert upstream not in out.parents and not out.exists(), out
    archive = os.environ.get('INFERGEN_VERIFIED_UPSTREAM_ARCHIVE')
    if archive:
        expected = '2d1cc7f12c913c7e93d958e808f4ead2588bd3a6dc3ea92dc11e1792477218e0'
        assert digest(Path(archive)) == expected, 'upstream archive digest mismatch'
        import tarfile
        with tarfile.open(archive, 'r:gz') as tf:
            for member in tf.getmembers():
                if member.isfile() and '/paper-repro/results/' not in member.name:
                    local = upstream / member.name.split('/', 1)[1]
                    assert hashlib.sha256(tf.extractfile(member).read()).hexdigest() == digest(local), local.name
    else:
        assert subprocess.check_output(['git', '-C', str(upstream), 'rev-parse', 'HEAD'], text=True).strip() == BASE
        assert not subprocess.check_output(['git', '-C', str(upstream), 'status', '--porcelain', '--untracked-files=no'])
    ds = a.datasets.resolve(strict=True)
    os.environ['INFERGEN_DATASETS_DIR'] = str(ds)
    sys.path.insert(0, str(upstream / 'paper-repro/scripts'))
    from bench_table1_fig8 import bench_table1_and_fig8ab
    import torch
    import transformers
    assert torch.cuda.device_count() == 1 and 'L20' in torch.cuda.get_device_name(0)
    ckpt = str(a.ckpt.resolve(strict=True))
    assert Path(ckpt, 'config.json').is_file()
    torch.cuda.reset_peak_memory_stats()
    started = datetime.now(timezone.utc).isoformat()
    measured = bench_table1_and_fig8ab(ckpt, a.model, [a.length], 3)
    key = str(a.length)
    counts = {k: len(measured[k][key]['round_latency_s']) for k in ('recompute_torch_compile', 'infergen_incremental_native')}
    receipt = dict(source='independent_measurement', schema_version=1, upstream_sha=BASE, model=a.model,
                   revision=a.revision, gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                   cuda=torch.version.cuda, transformers=transformers.__version__, input_tokens=a.length,
                   output_tokens_per_request=128, requests=8, batch=1, dtype='BF16',
                   upstream_native_allows_unverified_numerics=True,
                   recompute_attention='sdpa', synthesis_input_attention='eager',
                   govreport_sha256=digest(ds / 'govreport.json'), started_at=started,
                   finished_at=datetime.now(timezone.utc).isoformat(), status='Completed' if min(counts.values()) >= 3 else 'Partial',
                   round_counts=counts, peak_allocator_allocated_bytes=torch.cuda.max_memory_allocated(),
                   peak_allocator_reserved_bytes=torch.cuda.max_memory_reserved(), upstream_result=measured)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x') as f:
        json.dump(receipt, f, indent=2, allow_nan=False)
        f.write('\n')
    # Avoid losing completed data to a temporary container filesystem. This receipt contains no prompts.
    print('INFERGEN_TABLE1_RECEIPT=' + json.dumps(receipt, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
