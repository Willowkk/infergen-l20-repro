#!/usr/bin/env python3
"""Extract startup observations only from hash-bound Figure 6 terminal stdout."""
import argparse
import json
import re
from pathlib import Path

from archive_fig6_pair import file_sha, need

NUM = r'(\d+(?:\.\d+)?)'
PREFIX = r'^\((EngineCore|Worker_TP(\d+)) pid=\d+\) INFO .+? \[[^\]]+\] '
METRICS = {
    'backbone_compile_s': (r'\[backbone\] torch\.compile took ' + NUM + r' s in total', ('backbone_compile_s',)),
    'model_load': (r'Model loading took ' + NUM + ' GiB memory and ' + NUM + ' seconds', ('model_loading_gib', 'model_loading_s')),
    'cuda_graph': (r'Graph capturing finished in ' + NUM + ' secs, took ' + NUM + ' GiB', ('cuda_graph_s_rounded', 'cuda_graph_gib')),
    'kv_budget': (r'Available KV cache memory: ' + NUM + ' GiB', ('kv_budget_gib_reported',)),
}
METRICS = {k: (re.compile(PREFIX + pattern + '$'), fields) for k,(pattern,fields) in METRICS.items()}


def capture(pair_path, stdout, *, allow_missing_compile=False):
    pair = json.loads(pair_path.read_text())
    need(pair['source']=='independent_measurement' and pair['environment']=='target' and
         pair['same_worker_verified'] is True and pair['pod_exit_code']==0 and
         pair['terminal']['platform_state'] in ('done','success'), 'expected accepted target pair')
    sha = file_sha(stdout)
    need(sha==pair['terminal']['private_stdout_sha256'], 'stdout does not match accepted pair hash')
    model = re.escape(pair['model'])
    tp = pair['gpus']
    if allow_missing_compile:
        need(pair['model']=='Qwen3.5-4B' and pair['workload']=='govreport' and tp==1
             and pair['configuration'].get('qwen35_author_path_asymmetry') is True,'partial startup policy applies only to the audited Qwen3.5 case')
    tags = [fr'^=== Running native vLLM for {model} \(TP={tp}\) ===$',
            fr'^=== Emitting InferGen-vLLM \(.+\) for {model} ===$',
            fr'^=== Running InferGen-vLLM for {model} \(TP={tp}\) ===$',
            fr'^=== SUMMARY {model} ===$']
    lines = re.sub(r'\x1b\[[0-9;]*m','',stdout.read_text(errors='replace')).splitlines()
    starts = [[i for i,l in enumerate(lines) if re.fullmatch(tag,l)] for tag in tags]
    need(all(len(x)==1 for x in starts), 'unexpected benchmark arm boundaries')
    a,b,c,d = (x[0] for x in starts)
    need(a<b<c<d<lines.index('INFERGEN_JOB_EXIT=0'), 'out-of-order arm boundaries')
    arms={}
    ranks=set(range(tp))
    for name,lo,hi in [('native_vllm',a,b),('infergen_vllm',c,d)]:
        rows={k:{} for k in ranks}
        for line in lines[lo+1:hi]:
            for title,(pattern,fields) in METRICS.items():
                m=pattern.fullmatch(line)
                if not m:
                    continue
                need((m[2] is None)==(tp==1), 'invalid rank prefix')
                rank=int(m[2]) if m[2] is not None else 0
                need(rank in ranks and all(k not in rows[rank] for k in fields),'duplicate or invalid per-rank record')
                rows[rank].update(zip(fields,map(float,m.groups()[2:])))
        expect={'backbone_compile_s','model_loading_gib','model_loading_s','cuda_graph_s_rounded','cuda_graph_gib'}
        allow_unreported=allow_missing_compile and name=='native_vllm'
        if allow_unreported:
            expect.remove('backbone_compile_s')
        need(all(expect <= set(row) for row in rows.values()), 'incomplete startup observations')
        if allow_unreported:
            for row in rows.values():
                row.setdefault('backbone_compile_s',None)
        observed=[row['backbone_compile_s'] for row in rows.values()]
        arms[name]={'ranks':rows,'max_rank_backbone_compile_s':None if None in observed else max(observed)}
    record={'source':'derived_from_independent_terminal_stdout','environment':'target',
            'run_id':pair['run_id'],'upstream_sha':pair['upstream_sha'],'model':pair['model'],
            'workload':pair['workload'],'accepted_pair_sha256':file_sha(pair_path),'private_stdout_sha256':sha,
            'arms':arms, 'infergen_export_codegen_wall_s':None,'device_memory_peak_bytes':None,'host_memory_peak_bytes':None,
            'scope':'Startup logs from the benchmark arms only, not smoke. Compile totals are vLLM backbone per-rank observations; max rank is not wall clock, and capture time has whole-second resolution. Reported model load, graph storage and KV budget are not independent device or host peak memory.'}
    if allow_missing_compile:
        record['scope']+=' In this Qwen3.5 author-asymmetric case, a missing native backbone compile line is unreported, not zero or inferred from another timer.'
        record['partial_startup']=arms['native_vllm']['max_rank_backbone_compile_s'] is None
    return record


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('pair',type=Path); p.add_argument('stdout',type=Path); p.add_argument('output',type=Path)
    p.add_argument('--allow-missing-compile',action='store_true',help='report missing native timing for the audited Qwen3.5 GovReport case as null')
    a=p.parse_args()
    row=capture(a.pair,a.stdout,allow_missing_compile=a.allow_missing_compile)
    with a.output.open('x') as f:
        json.dump(row,f,indent=2,allow_nan=False)
        f.write('\n')


if __name__=='__main__':main()
