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
    lines = re.sub(r'\x1b\[[0-9;]*m','',stdout.read_text(errors='replace')).splitlines()
    return extract(pair_path, pair, lines, {'private_stdout_sha256':sha}, allow_missing_compile=allow_missing_compile)


def extract(pair_path, pair, lines, provenance, *, allow_missing_compile=False):
    model = re.escape(pair['model'])
    tp = pair['gpus']
    if allow_missing_compile:
        need(pair['model']=='Qwen3.5-4B' and pair['workload'] in ('govreport','humaneval') and tp==1
             and pair['configuration'].get('qwen35_author_path_asymmetry') is True,'partial startup policy applies only to the audited Qwen3.5 case')
    tags = [fr'^=== Running native vLLM for {model} \(TP={tp}\) ===$',
            fr'^=== Emitting InferGen-vLLM \(.+\) for {model} ===$',
            fr'^=== Running InferGen-vLLM for {model} \(TP={tp}\) ===$',
            fr'^=== SUMMARY {model} ===$']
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
            'workload':pair['workload'],'accepted_pair_sha256':file_sha(pair_path),**provenance,
            'arms':arms, 'infergen_export_codegen_wall_s':None,'device_memory_peak_bytes':None,'host_memory_peak_bytes':None,
            'scope':'Startup logs from the benchmark arms only, not smoke. Compile totals are vLLM backbone per-rank observations; max rank is not wall clock, and capture time has whole-second resolution. Reported model load, graph storage and KV budget are not independent device or host peak memory.'}
    if allow_missing_compile:
        record['scope']+=' In this Qwen3.5 author-asymmetric case, a missing native backbone compile line is unreported, not zero or inferred from another timer.'
        record['partial_startup']=arms['native_vllm']['max_rank_backbone_compile_s'] is None
    return record


def from_tls(pair_path, run_path, pods_path, tls_path, bundle_path, *, allow_missing_compile=False):
    from archive_fig6_pair import ARMS, BASE
    from archive_fig6_resources import collect, stamp

    read=lambda p:json.loads(p.read_bytes())
    pair, run, tls=read(pair_path),read(run_path)['data'],read(tls_path)
    need((pair['source'],pair['upstream_sha'],pair['environment'],pair['gpu'],pair['gpus'],
          pair['pod_exit_code'],pair['same_worker_verified'])==('independent_measurement',BASE,'target','NVIDIA L20',1,0,True),
         'expected accepted single-L20 target pair')
    pod,=read(pods_path)['data']
    origin=tuple(str(tls[k]) for k in ('run','trial','pod'))
    need(run['status'] in ('done','success') and pod['exit_status']==0 and pod.get('start_at') and pod.get('stop_at')
         and origin==tuple(str(v) for v in (run['sid'],run['runtime_context']['trial_id'],pod['sid']))
         and origin[:2]==tuple(str(pod[k]) for k in ('job_run_sid','trial_sid')),
         'TLS does not bind to exact terminal Run / Trial / Pod')
    windows,clock=collect(pair,tls,pod)
    low,high=stamp(pod['start_at']),stamp(pod['stop_at'])
    lines=sorted((stamp(r['emitted_at']),re.sub(r'\x1b\[[0-9;]*m','',r['content']).strip())
                 for page in tls['pages'] for r in page['data'] or []
                 if r.get('kubernetes_pod_name')==pod['pod_name'] and r.get('pod_file_path','').endswith('/stdout'))
    legacy_lfm2=pair['model']=='LFM2-2.6B' and pair['workload'] in ('humaneval','sharegpt')
    staging_markers=('INFERGEN_PHASE=verified_model_staging','weights/model.safetensors.part: OK',
                     'INFERGEN_PHASE=native_vllm_real_request') if legacy_lfm2 else ('INFERGEN_PHASE=snapshot_verified',)
    markers=[(t,s) for t,s in lines if s in ('INFERGEN_JOB_EXIT=0',*staging_markers)
             or s.startswith(('INFERGEN_FIG6_ARM_RECEIPTS=','INFERGEN_VLLM_MODEL_SMOKE='))]
    names=[s for _,s in markers]
    need(all(low<=t<=high for t,_ in markers) and names.count('INFERGEN_JOB_EXIT=0')==1
         and all(names.count(s)==1 for s in staging_markers)
         and [s for s in names if s in staging_markers]==list(staging_markers),'missing or mistimed model or terminal gate')
    smokes=[json.loads(s.partition('=')[2]) for _,s in markers if s.startswith('INFERGEN_VLLM_MODEL_SMOKE=')]
    need(len(smokes)==2 and not smokes[0]['generated_arch'] and bool(smokes[1]['generated_arch'])
         and all(x['gpu']==['NVIDIA L20'] and x['tp']==1 and x['output_tokens']>=1 for x in smokes),'missing real-token acceptance')
    payload,=[json.loads(s.partition('=')[2]) for _,s in markers if s.startswith('INFERGEN_FIG6_ARM_RECEIPTS=')]
    paths={'summary':bundle_path,**{x:bundle_path.with_suffix('.arms')/(x+'.json') for x in ('native','infergen','native_toks','infergen_toks')}}
    need({x:file_sha(path) for x,path in paths.items()}==pair['private_evidence_sha256'],'private bundle hash mismatch')
    need(all(payload[label]==read(paths[key]) for label,key in [('native','native'),('generated','infergen'),('pair','summary')]),
         'terminal embedded arm receipts differ from the accepted bundle')
    selected=[]
    for t,s in lines:
        if s.startswith(('=== Running native vLLM','=== Running InferGen-vLLM','=== Emitting InferGen-vLLM','=== SUMMARY')) or s=='INFERGEN_JOB_EXIT=0':
            need(low<=t<=high,'startup boundary falls outside the Pod')
        if s.startswith('=== Running native vLLM'):
            need(t<windows[ARMS[0]][0],'native startup occurs inside timing')
        if s.startswith('=== Running InferGen-vLLM'):
            need(windows[ARMS[0]][1]<t<windows[ARMS[1]][0],'generated startup occurs outside the inter-arm boundary')
        selected.append(s)
    result=extract(pair_path,pair,selected,{'private_tls_archive_sha256':file_sha(tls_path),
                    'terminal_binding':{'pod_exit_code':0,'business_exit':0,'rounds_matched_per_arm':3,'resets_matched_per_arm':4,
                                        'embedded_receipts_matched':3,'private_bundle_hash_matches':5,'clock_encoding':clock,
                                        'staging_log_style':'legacy_weight_checksum' if legacy_lfm2 else 'snapshot_verified'}},
                   allow_missing_compile=allow_missing_compile)
    result['source']='derived_from_independent_terminal_tls'
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('pair',type=Path); p.add_argument('stdout',type=Path); p.add_argument('output',type=Path)
    p.add_argument('--allow-missing-compile',action='store_true',help='report missing native timing for audited asymmetric Qwen3.5 cases as null')
    p.add_argument('--tls-binding',nargs=3,type=Path,metavar=('RUN_JSON','PODS_JSON','PRIVATE_SUMMARY'),
                   help='source is exact terminal TLS, bind all benchmark rounds to the accepted bundle')
    a=p.parse_args()
    row=(from_tls(a.pair,a.tls_binding[0],a.tls_binding[1],a.stdout,a.tls_binding[2],allow_missing_compile=a.allow_missing_compile)
         if a.tls_binding else capture(a.pair,a.stdout,allow_missing_compile=a.allow_missing_compile))
    with a.output.open('x') as f:
        json.dump(row,f,indent=2,allow_nan=False)
        f.write('\n')


if __name__=='__main__':main()
