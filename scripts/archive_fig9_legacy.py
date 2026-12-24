#!/usr/bin/env python3
"""Extract only public, independently verified Figure 9 counters and timings."""
import argparse
import hashlib
import json
import math
from pathlib import Path

BASE = 'e2a69855bb0de3663abef45b182dbc20e01dac01'
TAG = 'INFERGEN_COMPAT_FIG9_RECEIPT='
WORKLOADS = {'sharegpt_3turn': 96, 'overlap_50': 64, 'overlap_75': 64}
MODES = ('none_paged', 'auto_cow_paged', 'none_dense_copy')
COUNTERS = ('requests', 'hits', 'cached_prompt_tokens', 'total_prompt_tokens',
            'savepoints_sealed', 'cow_restores', 'evictions_blocks', 'evictions_snapshots',
            'cached_blocks', 'cached_snapshots', 'free_snapshots', 'suffix_captures', 'suffix_replays')


def extract(log, run_id):
    receipts = [json.loads(line[len(TAG):]) for line in log.splitlines() if line.startswith(TAG)]
    assert len(receipts) == 1, 'Expected exactly one completed benchmark receipt'
    raw, = receipts
    assert raw['upstream_sha'] == BASE and raw['gpu'] == 'NVIDIA L20'
    assert raw['source'] == 'independent_measurement' and raw['timed_repeats_per_arm'] == 1
    assert raw['kind'] == 'legacy_fig9_upstream_protocol'
    assert raw['cuda'] == '12.8' and raw['torch'] == '2.11.0+cu128' and raw['transformers'] == '5.9.0'
    src = raw['results']
    assert src['model_label'] == 'LFM2-2.6B' and src['recoverability'] == 'length_bound'
    assert type(src['length_bound_items_count']) is int
    assert set(src['workloads']) == set(WORKLOADS)
    output = {}
    for workload in raw['valid_rust_workloads']:
        n = WORKLOADS[workload]
        entry = src['workloads'][workload]
        assert entry['num_requests'] == n
        assert type(entry['exact_match_hits']) is int and 0 <= entry['exact_match_hits'] <= n
        result = {'requests': n, 'exact_match_hits': entry['exact_match_hits']}
        for mode in MODES:
            arm = entry[mode]
            assert arm['scheduler_backend'] == 'rust'
            secs, tokens = arm['wall_s'], arm['total_out_tokens']
            assert type(secs) in (int, float) and math.isfinite(secs) and secs > 0
            assert type(tokens) is int and 0 < tokens <= n * 128
            result[mode] = {'wall_s': secs, 'total_out_tokens': tokens, 'scheduler_backend': 'rust'}
        stats = entry['auto_cow_paged']['prefix_stats']
        assert all(type(stats[k]) is int and stats[k] >= 0 for k in COUNTERS)
        assert stats['requests'] == n and stats['hits'] <= n
        assert 0 <= stats['cached_prompt_tokens'] <= stats['total_prompt_tokens'] and stats['total_prompt_tokens'] > 0
        cs = {k: stats[k] for k in COUNTERS}
        cs['request_hit_rate'] = cs['hits'] / n
        cs['token_hit_rate'] = cs['cached_prompt_tokens'] / cs['total_prompt_tokens']
        result['auto_cow_paged']['prefix_stats'] = cs
        output[workload] = result
    assert output and len(output) == len(raw['valid_rust_workloads'])
    from datetime import datetime
    stamps = {key: datetime.fromisoformat(raw[key]).isoformat() for key in ('started_utc','finished_utc')}
    assert stamps['started_utc'] <= stamps['finished_utc']
    python = raw['python']
    assert len(python.split('.')) == 3 and all(x.isdigit() for x in python.split('.'))
    return dict(schema_version=1, source='independent_measurement', run_id=run_id,
                upstream_sha=BASE, hardware='1 NVIDIA L20', python=python, torch=raw['torch'],
                cuda=raw['cuda'], transformers=raw['transformers'], model='LFM2-2.6B',
                model_revision='36ed799f7024ef169ba92ffe184821835e15cc66',
                runner='scripts/run_fig9_legacy.py', raw_receipt_sha256=hashlib.sha256(
                    next(l.encode() for l in log.splitlines() if l.startswith(TAG))).hexdigest(),
                status='Partial', timed_repeats_per_arm=1, generation_limit=128, **stamps,
                recoverability=src['recoverability'], bounded_items=src['length_bound_items_count'], workloads=output,
                limits=['CUDA 12.8 compatibility stack; one timed measurement per upstream arm.',
                        'Dense comparison also disables the cache; not an isolated COW switch.',
                        'No separate prefill/decode timings, copy bytes, fixed 8 GiB budget or storage-device I/O measurement.'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('log', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--run-id', required=True)
    a = p.parse_args()
    import re
    assert re.fullmatch(r'l20-lfm2-fig9-legacy-[0-9]+', a.run_id)
    text = json.dumps(extract(a.log.read_text(errors='replace'), a.run_id), indent=2, allow_nan=False)
    with a.output.open('x') as f:
        f.write(text + '\n')


if __name__ == '__main__':
    main()
