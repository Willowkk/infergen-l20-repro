#!/usr/bin/env python3
"""Archive Figure 11(c–d) Transformers serial author-subset measurements."""
import argparse
import json
import math
import re
from pathlib import Path
from statistics import median
from archive_fig6_pair import BASE, file_sha, need

ARMS = ('native_hf', 'infergen_hf')
DATA = {'sharegpt': (32, 512, '1a5074614b4ca53ab88a32ee26fe851de59e02ff1ad699b3d24a22057487bf76'),
        'govreport': (16, 256, '359778bc1ca8f1ef0374f86b7fd434e2ce77513be5788be84f0cc744fe9aaa70')}
ROUND = re.compile(r'^\[(native_hf|infergen_hf)\]\[([^]]+)\]\[(sharegpt|govreport)\]\(n=(\d+)\) round ([123]): (\d+) tok / ([0-9.]+)s = ([0-9.]+) tok/s$')
MARKER = 'INFERGEN_FIG11_HF_ARM='


def capture(log, meta, workload):
    n, cap, digest = DATA[workload]
    need(meta['model'] in ('LFM2-2.6B','Qwen3-8B') and meta['upstream_sha']==BASE and
         meta['gpu']=='NVIDIA L20' and meta['gpus']==1 and meta['pod_exit_code']==0 and
         meta['same_worker_verified'] is True and meta['platform_state'] in ('done','success'), 'exact successful L20 worker required')
    if meta['environment']=='target':
        need((meta['torch'],meta['transformers'])==('2.14.0+cu130','5.22.2'), 'wrong target packages')
    else:
        need(meta['environment']=='compatibility', 'unknown environment')
    raw=log.read_text(errors='replace').splitlines()
    need(raw.count('INFERGEN_JOB_EXIT=0')==1, 'clean business exit missing')
    arm_pos={}; arm_records={}; timed={}
    for pos,line in enumerate(raw):
        if line.startswith(MARKER):
            a=json.loads(line[len(MARKER):]); arm=a['mode']
            need(arm in ARMS and arm not in arm_records, 'unexpected or duplicate arm receipt')
            arm_pos[arm]=pos;arm_records[arm]=a
        if (m:=ROUND.fullmatch(line)) and m[3]==workload:
            arm,model,_,sample,r,toks,wall,rate=m.groups(); key=(arm,int(r)); toks=int(toks); wall=float(wall); rate=float(rate)
            need(key not in timed and model==meta['model'] and int(sample)==n and n<=toks<=n*cap and
                 math.isfinite(wall) and wall>0 and math.isfinite(rate) and rate>0 and
                 toks/(wall+.000501)-.0051<=rate<=toks/max(wall-.000501,1.e-12)+.0051, 'unexpected round or timing/token mismatch')
            timed[key]=(pos,toks,wall,rate)
    need(set(arm_records)==set(ARMS) and len(timed)==6 and arm_pos[ARMS[0]]<arm_pos[ARMS[1]]<raw.index('INFERGEN_JOB_EXIT=0'),
         'must have independent native and generated subprocess receipts in order')
    out={}
    for arm in ARMS:
        pos,toks,wall,rate=map(list,zip(*(timed[arm,r] for r in (1,2,3)))); receipt=arm_records[arm]; w=receipt['workloads'][workload]
        need(pos==sorted(pos) and max(pos)<arm_pos[arm] and (arm==ARMS[0] or min(pos)>arm_pos[ARMS[0]]) and
             (w['num_prompts'],w['round_wall_s'],w['round_tok_s'],w['median_tok_s'])==(n,wall,rate,median(rate)),
             'arm log and summary disagree')
        need(math.isfinite(receipt['load_s']) and receipt['load_s']>=0, 'bad load time')
        out[arm]={**{k:w[k] for k in ('num_prompts','round_wall_s','round_tok_s','median_tok_s')},
                  'round_out_tokens':toks,'load_s':receipt['load_s']}
    return {**{k:meta[k] for k in ('environment','model','run_id','model_revision','upstream_sha','gpu','gpus','pod_exit_code',
                                  'same_worker_verified','started_utc','finished_utc','torch','transformers')},
            'schema_version':1,'source':'independent_measurement','figure':'fig11cd','workload':workload,
            'engine':'transformers','sample_count':n,'input_sha256':digest,'requested_sdpa_for_both':True,
            'sdpa_kernel_dispatch_measured':False,'sequence_agreement':None,'private_stdout_sha256':file_sha(log),
            'matched_pair_ratio':out['infergen_hf']['median_tok_s']/out['native_hf']['median_tok_s'],**out}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('log',type=Path);p.add_argument('metadata',type=Path)
    p.add_argument('workload',choices=tuple(DATA));p.add_argument('output',type=Path);a=p.parse_args()
    res=capture(a.log,json.loads(a.metadata.read_text()),a.workload)
    with a.output.open('x') as f:json.dump(res,f,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__':main()
