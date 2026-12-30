#!/usr/bin/env python3
"""Archive Figure 10's untimed scheduler cohorts; do not emit speedup data."""
import argparse
import json
import math
import re
from pathlib import Path

from archive_fig6_pair import BASE, file_sha, need

ARMS = ('shared_kv', 'independent_kv', 'native_vllm')
BUDGETS = (256, 1024)
MARKER = 'INFERGEN_FIG10AB_CONCURRENCY='


def capture(stdout, meta, budget=None):
    need(budget is None or budget in BUDGETS, 'unsupported cache budget')
    budgets = BUDGETS if budget is None else (budget,)
    need((meta['upstream_sha'],meta['gpu'],meta['gpus'],meta['pod_exit_code'],
          meta['same_worker_verified'],meta['torch'],meta['vllm']) ==
         (BASE,'NVIDIA L20',1,0,True,'2.14.0+cu130','0.34.0') and
         meta['platform_state'] in ('done','success'), 'exact successful target Worker required')
    lines = stdout.read_text(errors='replace').splitlines()
    need(lines.count('INFERGEN_JOB_EXIT=0')==1 and lines.count('INFERGEN_PHASE=snapshot_verified')==1 and
         not any(s.startswith(('INFERGEN_FIG10AB_ARM=','INFERGEN_FIG10AB_SUMMARY=')) for s in lines),
         'expected one source/exit and an untimed diagnostic')
    start = lines.index('INFERGEN_PHASE=snapshot_verified')
    end = lines.index('INFERGEN_JOB_EXIT=0')
    data = {}
    for i,line in enumerate(lines):
        if not line.startswith(MARKER):
            continue
        need(start<i<end, 'out-of-order cohort')
        x=json.loads(line[len(MARKER):]); b=x['budget_mib']; a=x['arm']
        need(b in BUDGETS and a in ARMS and (b,a) not in data, 'wrong/duplicate cohort')
        need(x['requests']==32 and x['output_tokens']==4096 and
             x['sharing_targets_observed']==(0 if a=='independent_kv' else 10) and
             re.fullmatch(r'[a-f0-9]{64}',x['prompt_token_sha256']), 'model, switch, or workload mismatch')
        hist={int(k):v for k,v in x['running_count_histogram'].items()}
        u=x['peak_observed_kv_utilization_fraction']; w=x['peak_observed_waiting_including_deferred']
        need(hist and all(0<=k<=32 and type(v) is int and v>0 for k,v in hist.items()) and
             0<x['peak_observed_running']==max(hist) and sum(hist.values())==x['scheduler_snapshots'] and
             type(w) is int and 0<=w<=32 and isinstance(u,(int,float)) and not isinstance(u,bool) and
             math.isfinite(u) and 0<=u<=1, 'invalid scheduler snapshots')
        data[b,a]={k:x[k] for k in ('prompt_token_sha256','requests','output_tokens','sharing_targets_observed',
                                    'scheduler_snapshots','peak_observed_running','peak_observed_waiting_including_deferred',
                                    'peak_observed_kv_utilization_fraction','running_count_histogram')}
    need(set(data)=={(b,a) for b in budgets for a in ARMS} and len({x['prompt_token_sha256'] for x in data.values()})==1,
         'need three cohorts per requested budget and identical input hashes')
    return {'source':'independent_measurement','scope':'observed_scheduler_concurrency_untimed',
            'upstream_sha':BASE,'run_id':meta['run_id'],'model':'Gemma3n-E2B','gpu':'NVIDIA L20','gpus':1,
            'environment':'target','pod_exit_code':0,'private_stdout_sha256':file_sha(stdout),
            'budgets':{str(b):{a:data[b,a] for a in ARMS} for b in budgets},
            'limits':'One untimed cohort per arm and budget; frontend scheduler snapshots, not theoretical capacity, kernel occupancy, or physical bytes.'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stdout',type=Path);p.add_argument('metadata',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--budget-mib',type=int,choices=BUDGETS,help='A single-budget worker must still supply all three arms')
    a=p.parse_args(); row=capture(a.stdout,json.loads(a.metadata.read_text()),a.budget_mib)
    with a.output.open('x') as f:json.dump(row,f,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__':main()
