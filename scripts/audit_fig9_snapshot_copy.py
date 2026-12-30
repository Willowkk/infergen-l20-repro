#!/usr/bin/env python3
"""Separate capture and restore payload in the real full-weight Figure 9 CPU probe."""
import argparse
from collections import Counter
from functools import wraps
import hashlib
import json
from pathlib import Path
import sys
import tempfile


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def audited_run(args):
    from fig9_lfm2_full_weight_cpu import main as run
    import torch
    from infergen.runtime.batch import prefix_pool
    from infergen.runtime.batch.prefix_pool import HeterogeneousSnapshotPool as Pool

    methods = {'capture': 'capture_snapshot', 'restore': 'restore_snapshot_cow'}
    original = {k: getattr(Pool, v) for k, v in methods.items()}
    copy = prefix_pool._d2d_copy_tensor
    stack = []
    events = {name: [] for name in methods}

    def monitor(name, fn):
        @wraps(fn)
        def measured(self, src, dst, length):
            if stack:
                raise RuntimeError('unexpected nested snapshot operations')
            event = {'prefix_tokens': length, 'tensor_copies': 0, 'payload_bytes': 0}
            stack.append(event)
            try:
                value = fn(self, src, dst, length)
            finally:
                stack.pop()
            events[name].append(event)
            return value
        return measured

    @wraps(copy)
    def counted(dst, src, rt, stream_ptr):
        if len(stack) != 1 or dst.shape != src.shape or dst.dtype != src.dtype:
            raise RuntimeError('unexpected snapshot helper arguments')
        value = copy(dst, src, rt, stream_ptr)
        stack[-1]['tensor_copies'] += 1
        stack[-1]['payload_bytes'] += src.numel() * src.element_size()
        return value

    before = sys.argv
    with tempfile.TemporaryDirectory(prefix='snapshot-copy-') as tmp:
        receipt = Path(tmp) / 'base.json'
        sys.argv = [before[0], str(args.upstream), str(args.snapshot), str(args.manifest), str(args.datasets), str(receipt)]
        try:
            for key, attr in methods.items():
                setattr(Pool, attr, monitor(key, original[key]))
            prefix_pool._d2d_copy_tensor = counted
            run()
        finally:
            sys.argv = before
            prefix_pool._d2d_copy_tensor = copy
            for key, attr in methods.items():
                setattr(Pool, attr, original[key])
        result = json.loads(receipt.read_text())
    c = result['rows']['auto_cow']['cache_stats']
    if (len(events['capture']), len(events['restore'])) != (c['savepoints_sealed'], c['cow_restores']):
        raise RuntimeError('snapshot calls did not reconcile with scheduler counters')
    if not events['restore'] or any(e['payload_bytes'] <= 0 or e['tensor_copies'] <= 0 for records in events.values() for e in records):
        raise RuntimeError('expected real tensor copies for the full-weight hybrid model')
    if sum(e['prefix_tokens'] for e in events['restore']) != result['rows']['auto_cow']['phase_counts']['restored_tokens']:
        raise RuntimeError('restored lengths differ from scheduler admission')
    totals = {k: dict(operations=len(v), tensor_copies=sum(e['tensor_copies'] for e in v),
                      payload_bytes=sum(e['payload_bytes'] for e in v)) for k, v in events.items()}
    return dict(result, run_id='cpu-fig9-lfm2-snapshot-copy-01', snapshot_copy_audit={
        'events': events, 'totals': totals, 'scope': 'Executed CPU Tensor.copy_ logical payload in the heterogeneous snapshot helper. Not paged KV COW, CUDA traffic, DRAM counters, or storage I/O.'},
        audit_script_sha256=sha(Path(__file__)), platform=sys.platform, torch_threads=torch.get_num_threads())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('upstream', 'snapshot', 'manifest', 'datasets', 'output'):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    up = a.upstream.resolve(strict=True)
    if sys.platform != 'linux' or a.output.exists() or up in a.output.resolve().parents:
        p.error('use Linux CPU and a new output file outside the fixed tree')
    sys.path.insert(0, str(up))
    evidence = audited_run(a)
    with a.output.open('x') as f:
        json.dump(evidence, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
