#!/usr/bin/env python3
"""Validate SGLang Figure 11 counters and terminal provenance without exporting tokens."""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import median

from archive_fig6_pair import BASE, file_sha, need
from run_fig11_sglang import DATA_SHA, WORKLOADS

ARMS = ('native', 'infergen')
STACK = {'torch':'2.14.1+cu130','transformers':'5.19.0','sglang':'0.5.23'}
PAIR = 'INFERGEN_FIG11_SGLANG_PAIR='
ROUND = 'INFERGEN_FIG11_SGLANG_ROUND='


def check_pair(pair, workload):
    n, cap = WORKLOADS[workload]
    need(pair['upstream_sha']==BASE and pair['workload']==workload and pair['gpu']=='NVIDIA L20' and
         pair['workload_sha256']==DATA_SHA[workload] and pair['software']==STACK, 'invalid SGLang model environment or inputs')
    need(set(pair['arms'])==set(ARMS), 'invalid SGLang arms')
    digests = set()
    for arm in ARMS:
        x=pair['arms'][arm]; d=x['prompt_sha256'];digests.add(d)
        need(re.fullmatch(r'[0-9a-f]{64}',d) and (x['requests'],x['max_output_tokens'],x['warmup_requests'],x['confirmed_cache_resets'])==(n,cap,8,4)
             and x['generated_forward_observed'] is (arm=='infergen'), 'SGLang workload, reset or forward gate failed')
        rounds=x['rounds']; need([r['round'] for r in rounds]==[1,2,3], 'expected three timed rounds')
        for r in rounds:
            t,c,v=r['wall_s'],r['output_tokens'],r['throughput_tok_s']
            need(math.isfinite(t) and t>0 and type(c) is int and n<=c<=n*cap and math.isclose(v,c/t,rel_tol=1e-12), 'invalid SGLang throughput')
        need(x['median_tok_s']==median(r['throughput_tok_s'] for r in rounds),'invalid SGLang median')
    need(len(digests)==1 and math.isclose(pair['throughput_ratio'],pair['arms']['infergen']['median_tok_s']/pair['arms']['native']['median_tok_s'],rel_tol=1e-12), 'SGLang pair mismatch')
    g=pair['greedy_agreement']
    need(g['requests']==n and 0<=g['exact_sequence_matches']<=g['first_token_matches']<=n and 0<=g['mean_prefix_match_ratio']<=1 and g['token_round']==1,'invalid SGLang greedy agreement')


def capture(stdout, meta, workload):
    need(meta['same_worker_verified'] is True and meta['pod_exit_code']==0 and meta['platform_state'] in ('done','success') and
         re.fullmatch(r'l20-fig11cd-[a-z0-9-]+',meta['run_id']), 'matching successful L20 Worker required')
    lines=stdout.read_text(errors='replace').splitlines()
    need(lines.count('INFERGEN_JOB_EXIT=0')==1 and 'INFERGEN_SGLANG_TRITON_OK=1' in lines, 'missing clean completion or Triton gate')
    stop=lines.index('INFERGEN_JOB_EXIT=0'); candidates=[]; observed=[]
    for i,s in enumerate(lines):
        if s.startswith(PAIR):
            x=json.loads(s[len(PAIR):]);
            if x['workload']==workload:candidates.append((x,i))
        if s.startswith(ROUND):
            x=json.loads(s[len(ROUND):]);
            if x['workload']==workload:observed.append((x,i))
    (pair,pos),=candidates
    check_pair(pair,workload)
    need(pair['model'].split('/')[-1]==meta['model'] and pair['model_revision']==meta['model_revision'] and
         pair['checkpoint_manifest_sha256']==meta['checkpoint_manifest_sha256'], 'wrong SGLang checkpoint')
    expected=[dict(arm=arm,workload=workload,**r) for arm in ARMS for r in pair['arms'][arm]['rounds']]
    need([x for x,_ in observed]==expected and all(i<pos<stop for _,i in observed), 'final SGLang pair differs from timed messages')
    return {**pair,'model':meta['model'],'source':'independent_measurement','engine':'sglang','environment':'target',
            'matched_pair_ratio':pair['throughput_ratio'],'same_worker_verified':True,'pod_exit_code':0,'gpus':1,
            'run_id':meta['run_id'],'private_stdout_sha256':file_sha(stdout)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stdout',type=Path);p.add_argument('metadata',type=Path)
    p.add_argument('workload',choices=WORKLOADS);p.add_argument('output',type=Path)
    a=p.parse_args();x=capture(a.stdout,json.loads(a.metadata.read_text()),a.workload)
    with a.output.open('x') as f:
        json.dump(x,f,allow_nan=False,indent=2);f.write('\n')


if __name__=='__main__':main()
