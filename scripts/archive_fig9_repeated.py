#!/usr/bin/env python3
"""Export only audited successful Figure 9 supplemental measurements."""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import median

from archive_fig9_legacy import BASE, COUNTERS, MODES, WORKLOADS

TAG = 'INFERGEN_FIG9_ROUND='


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def extract(text, run_id, pod_exit):
    require(pod_exit == 0, 'expected verified pod exit 0')
    require(re.fullmatch(r'l20-[a-z0-9.-]+', run_id), 'use a public run label')
    source = [json.loads(line[len(TAG):]) for line in text.splitlines() if line.startswith(TAG)]
    require(len(source) == 3, 'expected three completed round markers')
    out = {key:{'arms':{mode:[] for mode in MODES}} for key in WORKLOADS}
    signature = None
    slot_levels = set()
    for sequence, rec in enumerate(source, 1):
        meta, result = rec['metadata'],rec['result']
        sig = tuple(meta[k] for k in ('model','gpu','torch','transformers'))
        require(meta['round'] == sequence and meta['valid'] is True and meta['upstream_sha'] == BASE and
                sig[0] in ('LFM2-2.6B','Qwen3-8B') and sig[1] == 'NVIDIA L20' and result['model_label'] == sig[0] and
                meta['kv_planner_budget_bytes'] == 8 * 2**30, 'incorrect run metadata')
        require(signature is None or sig == signature, 'software/model changed between rounds')
        require(all(isinstance(x,str) and re.fullmatch(r'[A-Za-z0-9.+-]{1,90}',x) for x in sig[2:]), 'invalid versions')
        signature = sig
        require(meta.get('phase_diagnostic', False) is False,
                'instrumented phase diagnostics are not reference benchmark timings')
        intervention = meta.get('snapshot_slot_intervention')
        require(intervention is None or (sig[0] == 'LFM2-2.6B' and type(intervention) is int and intervention in (32, 128)),
                'unsupported snapshot sensitivity level')
        slot_levels.add(intervention)
        require(len(slot_levels) == 1, 'cannot combine differing snapshot intervention levels')
        pools = iter(meta['pools_in_upstream_order'])
        require(len(meta['pools_in_upstream_order'])==9 and set(result['workloads'])==set(WORKLOADS), 'workload or pool coverage')
        for name, wl in result['workloads'].items():
            n = WORKLOADS[name]
            require(wl['num_requests']==n and type(wl['exact_match_hits']) is int and 0<=wl['exact_match_hits']<=n, 'invalid request counts')
            bucket = out[name]
            require(bucket.setdefault('exact_input_repeats',wl['exact_match_hits'])==wl['exact_match_hits'], 'inconsistent request repeats')
            for mode in MODES:
                arm,pool=wl[mode],next(pools)
                sec,toks = arm['wall_s'],arm['total_out_tokens']
                require(arm['scheduler_backend']=='rust' and math.isfinite(sec) and sec>0 and type(toks) is int and 0<toks<=n*128, 'invalid Rust timing')
                active = mode=='auto_cow_paged'
                require(pool['prefix_enabled'] is active and [x['requests'] for x in pool['calls']]==[2,n], 'warmup or pool mode did not match')
                copy_bytes = pool['calls'][1]['snapshot_d2d_helper_bytes']
                b={k:pool['backing'][k] for k in ('active_backing_bytes','snapshot_backing_bytes','combined_backing_bytes','slots','snapshot_slots')}
                require(all(type(x) is int and x>=0 for x in (*b.values(),copy_bytes)) and b['slots']>0 and
                        max(b['active_backing_bytes'],b['snapshot_backing_bytes'])<=b['combined_backing_bytes']<=b['active_backing_bytes']+b['snapshot_backing_bytes'], 'invalid state pool accounting')
                row = {'round':sequence,'wall_s':sec,'output_tokens':toks,'tok_per_s':toks/sec,
                       'snapshot_d2d_helper_bytes':copy_bytes,'backing':b}
                if active and intervention is not None:
                    require(b['snapshot_slots'] == intervention, 'observed snapshot slots differ from treatment')
                if active:
                    stats = {k:arm['prefix_stats'][k] for k in COUNTERS}
                    require(all(type(v) is int and v>=0 for v in stats.values()) and stats['requests']==n and stats['hits']<=n and
                            0<=stats['cached_prompt_tokens']<=stats['total_prompt_tokens'] and stats['total_prompt_tokens']>0, 'invalid cache counters')
                    row['cache_counters']=stats
                bucket['arms'][mode].append(row)
    for bucket in out.values():
        arms=bucket['arms']
        for mode, rows in arms.items():
            bucket.setdefault('summary',{})[mode] = {f'median_{m}':median(x[m] for x in rows) for m in ('wall_s','tok_per_s','snapshot_d2d_helper_bytes')}
        stats = bucket['summary']
        bucket['auto_vs_no_cache_wall_delta_pct']=(stats['auto_cow_paged']['median_wall_s']/stats['none_paged']['median_wall_s']-1)*100
    model,gpu,torch,transformers=signature
    intervention, = slot_levels
    return {'source':'independent_measurement','run_id':run_id,'upstream_sha':BASE,'model':model,'gpu':gpu,
            **({'snapshot_slot_intervention':intervention,'comparison_scope':'supplemental_snapshot_sensitivity'} if intervention is not None else {}),
            'torch':torch,'transformers':transformers,'pod_exit_code':pod_exit,'timed_repeats_per_arm':3,
            'kv_planner_budget_bytes':8*2**30,'workloads':out,
            'limits':'Snapshots are outside the stated active KV planner budget. Logical bytes at the snapshot D2D helper only; not interconnect traffic, all COW bytes, or physical storage I/O. Warmup and upstream numerical policy unchanged.'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('log',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--run-id',required=True)
    p.add_argument('--pod-exit',required=True,type=int)
    a=p.parse_args()
    raw = extract(a.log.read_text(errors='replace'),a.run_id,a.pod_exit)
    with a.output.open('x') as f:
        json.dump(raw,f,indent=2,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
