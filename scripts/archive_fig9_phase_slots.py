#!/usr/bin/env python3
"""Redact and validate one same-worker LFM2 Figure 9 phase/slot intervention."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median

from archive_fig9_legacy import BASE, COUNTERS, MODES, WORKLOADS
from archive_fig9_repeated import TAG, require

PHASES = ('prefill_uncached', 'prefill_prefix', 'decode_forward', 'decode_chunk')
ORDER = [(1, 32), (1, 128), (2, 128), (2, 32), (3, 32), (3, 128)]


def count(x):
    return type(x) is int and x >= 0


def extract(raw, run_id, platform_state, pod_exit, stdout_sha256, model='LFM2-2.6B'):
    require(model in ('LFM2-2.6B','Qwen3-8B'), 'unrecognized Figure 9 model')
    order = ORDER if model=='LFM2-2.6B' else [(i,None) for i in (1,2,3)]
    levels = (32,128) if model=='LFM2-2.6B' else (None,)
    require(platform_state in ('done', 'success') and pod_exit == 0, 'worker did not finish cleanly')
    require(bool(re.fullmatch(r'l20-[a-z0-9.-]+', run_id)), 'use only a public run label')
    require(hashlib.sha256(raw).hexdigest() == stdout_sha256, 'stdout digest differs from same-Pod receipt')
    lines = raw.decode('utf-8', errors='replace').splitlines()
    require([s for s in lines if s.startswith('INFERGEN_JOB_EXIT=')] == ['INFERGEN_JOB_EXIT=0'], 'invalid wrapper exit')
    require(all(x in lines for x in ('upstream.tar.gz: OK', 'fig9-inputs.tar.gz: OK')), 'missing input checks')
    outputs = [json.loads(s[len(TAG):]) for s in lines if s.startswith(TAG)]
    require(len(outputs) == len(order), 'incorrect number of phase cohorts')
    cohorts = []
    for expected, record in zip(order, outputs):
        m, r = record['metadata'], record['result']
        repeat, slots = expected
        require((m['round'], m['snapshot_slot_intervention']) == expected and m['phase_diagnostic'] is True
                and m['valid'] is True and m['upstream_sha'] == BASE, 'incorrect cohort identity or order')
        require((m['model'], r['model_label'], m['gpu'], m['torch'], m['transformers'], m['kv_planner_budget_bytes']) ==
                (model, model, 'NVIDIA L20', '2.14.0+cu130', '5.22.2', 8*2**30), 'wrong model or stack')
        require(set(r['workloads']) == set(WORKLOADS) and len(m['pools_in_upstream_order']) == 9, 'missing workload/pool')
        workloads = {}
        pools = iter(m['pools_in_upstream_order'])
        for workload in WORKLOADS:
            w = r['workloads'][workload]
            n = WORKLOADS[workload]
            require(w['num_requests'] == n and count(w['exact_match_hits']) and w['exact_match_hits'] <= n, 'wrong inputs')
            arms = {}
            for mode in MODES:
                a, pool = w[mode], next(pools)
                enabled = mode == 'auto_cow_paged'
                require(a['scheduler_backend'] == 'rust' and math.isfinite(a['wall_s']) and a['wall_s'] > 0
                        and a['total_out_tokens'] == n*128, 'bad Rust timing/output')
                require(pool['prefix_enabled'] is enabled and [c['requests'] for c in pool['calls']] == [2, n], 'wrong arm or warmup')
                call = pool['calls'][1]
                b = {k: pool['backing'][k] for k in ('active_backing_bytes','snapshot_backing_bytes','combined_backing_bytes','slots','snapshot_slots')}
                has_snapshot = enabled and model=='LFM2-2.6B'
                require(all(count(x) for x in b.values()) and b['slots'] > 0 and b['active_backing_bytes'] > 0
                        and b['snapshot_slots'] == (slots if has_snapshot else 0) and (b['snapshot_backing_bytes'] > 0) == has_snapshot
                        and b['active_backing_bytes'] + b['snapshot_backing_bytes'] == b['combined_backing_bytes'], 'invalid measured backing')
                phase = call['phase_diagnostic']
                c = {k: phase[k] for k in ('admitted_requests','retry_admissions','admitted_tokens','restored_tokens','scheduled_suffix_tokens')}
                require(all(count(x) for x in c.values()) and c['admitted_requests'] == n + c['retry_admissions']
                        and c['admitted_tokens'] > 0 and c['admitted_tokens'] == c['restored_tokens'] + c['scheduled_suffix_tokens']
                        and count(call['snapshot_d2d_helper_bytes']), 'inconsistent admission')
                samples = {}
                for name in PHASES:
                    v = phase['phase_samples'][name]
                    row = {k: v[k] for k in ('calls','host_ms','cuda_stream_ms')}
                    require(count(row['calls']) and all(type(row[k]) in (int,float) and math.isfinite(row[k]) and row[k] >= 0
                            and (row[k] > 0) == (row['calls'] > 0) for k in ('host_ms','cuda_stream_ms')), 'invalid phase counters')
                    samples[name] = row
                p = samples['prefill_prefix' if enabled else 'prefill_uncached']
                require(p['calls'] > 0, 'missing measured Prefill calls')
                row = dict(wall_s=a['wall_s'], output_tokens=a['total_out_tokens'], admissions=c, backing=b, phase_samples=samples,
                           prefill_admission_cuda_stream_ms=p['cuda_stream_ms'], snapshot_d2d_helper_bytes=call['snapshot_d2d_helper_bytes'])
                if enabled:
                    stats = {k: a['prefix_stats'][k] for k in COUNTERS}
                    require(all(count(x) for x in stats.values()) and stats['requests'] == n and stats['hits'] <= n
                            and stats['cached_prompt_tokens'] == c['restored_tokens'] and stats['cow_restores'] <= stats['hits'], 'cache counters disagree with phase meter')
                    row['cache_counters'] = stats
                else:
                    require(c['restored_tokens'] == 0 and call['snapshot_d2d_helper_bytes'] == 0, 'no-cache arm restored state')
                arms[mode] = row
            workloads[workload] = dict(requests=n, exact_input_repeats=w['exact_match_hits'], arms=arms)
        cohorts.append(dict(repeat=repeat, snapshot_slots=slots, workloads=workloads))
    summary = {}
    for w in WORKLOADS:
        summary[w] = {}
        for slots in levels:
            arms = [x['workloads'][w]['arms'] for x in cohorts if x['snapshot_slots'] == slots]
            summary[w][str(slots) if slots is not None else 'default'] = {
                mode: dict(median_wall_s=median(a[mode]['wall_s'] for a in arms),
                           median_prefill_admission_cuda_stream_ms=median(a[mode]['prefill_admission_cuda_stream_ms'] for a in arms),
                           median_snapshot_d2d_helper_bytes=median(a[mode]['snapshot_d2d_helper_bytes'] for a in arms),
                           median_restored_tokens=median(a[mode]['admissions']['restored_tokens'] for a in arms),
                           **({f'median_{key}':median(a[mode]['cache_counters'][key] for a in arms)
                               for key in ('hits','evictions_snapshots')} if mode == 'auto_cow_paged' else {})) for mode in MODES}
    return dict(source='independent_measurement', environment='target',
                scope='supplemental_phase_and_snapshot_intervention' if model=='LFM2-2.6B' else 'supplemental_phase_default_capacity',
                run_id=run_id, upstream_sha=BASE, model=model, gpu='NVIDIA L20', torch='2.14.0+cu130',
                transformers='5.22.2', platform_state=platform_state, pod_exit_code=pod_exit, exact_worker_stdout_sha256=stdout_sha256,
                kv_planner_budget_bytes=8*2**30, cohorts=cohorts, summary=summary,
                limitations=('Three repeats per slot count in one allocation; snapshot backing is additional to the active planner budget. Prefill admission includes restore and first token. CUDA events include stream gaps, not summed kernel time; decode paths can be nested. Instrumented wall times are not the reference benchmark. Snapshot helper counts logical tensor bytes, not all COW traffic or physical device I/O.' if model=='LFM2-2.6B' else 'Three default-capacity repeats in one allocation; attention-only prefix reuse has no hybrid snapshots. Prefill admission includes restore and first token. CUDA stream events are not pure kernel sums. Instrumented timings do not replace the reference or establish physical I/O.'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stdout', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--run-id', required=True)
    p.add_argument('--platform-state', required=True)
    p.add_argument('--pod-exit', type=int, required=True)
    p.add_argument('--stdout-sha256', required=True, help='Independently recorded hash from the same terminal worker')
    p.add_argument('--model', choices=('LFM2-2.6B','Qwen3-8B'), default='LFM2-2.6B')
    a = p.parse_args()
    result = extract(a.stdout.read_bytes(), a.run_id, a.platform_state, a.pod_exit, a.stdout_sha256, a.model)
    with a.out.open('x') as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write('\n')


if __name__ == '__main__':
    main()
