#!/usr/bin/env python3
"""Archive real Figure 7 timings, without treating unequal author arms as a fair speedup."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median

from archive_fig6_pair import BASE, WORKLOADS, need

TIMING = re.compile(r'^\[fig7\]\[(NanoGPT41|NanoGPT85|Ouro-2\.6B)\]\[(recompute|handwritten|infergen_native)\]\[(sharegpt|humaneval|govreport)\] r([123]): (\d+) tok / ([\d.]+)s = ([\d.]+) tok/s$')
VLLM = re.compile(r'^\[infergen_vllm\]\[(NanoGPT41|NanoGPT85|Ouro-2\.6B)\]\[(sharegpt|humaneval|govreport)\] round ([123])/3: (\d+) tok / ([\d.]+)s = ([\d.]+) tok/s$')
NANO = 'INFERGEN_FIG7_AUTHOR_FOUR_ARM_RECEIPT='
OURO = 'INFERGEN_FIG7_OURO_RECEIPT='


def extract(raw, meta):
    model=meta['model']; ouro=model=='Ouro-2.6B'; tag=OURO if ouro else NANO
    need(model in ('Ouro-2.6B','NanoGPT41','NanoGPT85') and re.fullmatch(r'l20-fig7-[a-z0-9.-]+',meta['run_id']), 'invalid public identity')
    need(meta['exact_worker_verified'] is True and meta['platform_state'] in ('done','success','failed','stopped')
         and meta['stdout_sha256']==hashlib.sha256(raw).hexdigest(), 'not verified terminal data')
    arm_names={'recompute':'recompute_torch_compile','handwritten':'handwritten_authors' if ouro else 'handwritten_serial',
               'infergen_native':'infergen_native','infergen_vllm':'infergen_vllm'}
    lines=raw.decode(errors='replace').splitlines()
    hashes=('upstream.tar.gz: OK','datasets/sharegpt.json: OK','datasets/humaneval.json: OK','datasets/govreport.json: OK')
    need(all(h in lines for h in hashes),'missing source or workload gate')
    if ouro:
        need('INFERGEN_PHASE=snapshot_verified' in lines and any('layers=48 ut_steps=4 sites=192' in x for x in lines),'wrong Ouro checkpoint/topology')
    else:
        need('fig7-nanogpt-align-input-vocab.patch: OK' in lines and 'tokenizer/tokenizer.json: OK' in lines,'missing NanoGPT checkpoints')
    summary=[json.loads(x[len(tag):]) for x in lines if x.startswith(tag)]
    need(len(summary)<=1,'ambiguous final receipt')
    final=summary[0] if summary else None
    clean=meta['platform_state'] in ('done','success') and meta['pod_exit_code']==0 and lines.count('INFERGEN_JOB_EXIT=0')==1 and final is not None
    isolated=[x.partition('=')[2] for x in lines if x.startswith('INFERGEN_OURO_ISOLATED=')]
    need(not isolated or (ouro and isolated in (['generated'],['handwritten'])), 'unexpected Figure 7 isolation mode')
    selected = set(arm_names.values()) if not isolated else (
        {'infergen_native','infergen_vllm'} if isolated[0]=='generated' else {'recompute_torch_compile','handwritten_authors'})
    if final:
        need(final.get('model_label' if ouro else 'model')==model and set(final['systems'])==selected,'unexpected model or arms in final receipt')
        if isolated==['handwritten']:
            need(final['systems']['recompute_torch_compile']=={'skipped':True},'isolated handwritten job unexpectedly ran recompute')
    observed_arms=selected-({'recompute_torch_compile'} if isolated==['handwritten'] else set())
    data={w:{} for w in WORKLOADS}
    for line in lines:
        if m:=TIMING.fullmatch(line):
            name,arm,w,j,t,s,r=m.groups()
        elif m:=VLLM.fullmatch(line):
            name,w,j,t,s,r=m.groups();arm='infergen_vllm'
        else:
            continue
        need(name==model,'foreign model timing')
        j,t,s,r=int(j),int(t),float(s),float(r)
        n,cap=WORKLOADS[w]
        if arm=='recompute':
            n=(4 if w=='govreport' else 8) if ouro else (8 if w=='govreport' else 16)
            cap=min(cap,128)
        elif arm=='handwritten':
            n=16 if ouro and w=='govreport' else 32
        margin=.000501 if arm=='infergen_vllm' else .005001
        need(0<t<=n*cap and s>margin and t/(s+margin)-.0051<=r<=t/(s-margin)+.0051,'invalid output count or printed rate')
        k=arm_names[arm]
        need(k in observed_arms,'unexpected timed arm in isolated run')
        z=data[w].setdefault(k,dict(configured_request_limit=n,configured_output_limit=cap,observations=[]))
        z['observations'].append(dict(round=j,output_tokens=t,wall_s_log=s,tok_s=r))
    notes={}
    for w,b in data.items():
        for arm,z in b.items():
            obs=z['observations']; reps=2 if arm=='recompute_torch_compile' else 3; rr=[a['round'] for a in obs]
            x=final['systems'][arm].get(w) if final else None
            # Ouro's upstream vLLM tries shorter contexts after a failed worker. Use the
            # final successful block only when confirmed by the actual summary, and retain extras.
            if arm=='infergen_vllm' and ouro and len(obs)>reps and x:
                z['earlier_worker_observations']=obs[:-reps]; obs=obs[-reps:]; z['observations']=obs;rr=[a['round'] for a in obs]
            valid=rr==list(range(1,reps+1)) and clean and x is not None
            if valid:
                values=[a['tok_s'] for a in obs]
                need(x['round_tok_s']==values and abs(x['median_tok_s']-median(values))<=.00501,'summary differs from actual rounds')
                if arm=='infergen_vllm':
                    need(x['round_out_tokens']==[a['output_tokens'] for a in obs],'vLLM output count mismatch')
                z['author_scope_complete']=True;z['median_tok_s']=x['median_tok_s']
            else:
                z['author_scope_complete']=False;z['median_tok_s']=None
            z['required_author_observations']=reps
    if ouro and final:
        vllm=final['systems'].get('infergen_vllm',{}); native=final['systems'].get('infergen_native',{});cfg=native.get('_native_cfg')
        notes={'unrolled_attention_sites':192,'layers':48,'loop_steps':4,'direct_emit_s':final['direct_vllm_emit'].get('emit_s'),
               'direct_emit_ok':final['direct_vllm_emit'].get('ok'),'vllm_used_context':vllm.get('_max_model_len'),
               'native_configuration':{k:cfg[k] for k in ('max_batch_size','max_seq_len','use_cudagraph')} if cfg else None,
               'arms_with_error':[k for k,v in final['systems'].items() if 'error' in v]}
    all_arms=clean and all(set(w)==set(arm_names.values()) and all(a['author_scope_complete'] for a in w.values()) for w in data.values())
    result=dict(source='independent_measurement' if all_arms else 'independent_attempt',environment='target',upstream_sha=BASE,
                run_id=meta['run_id'],model=model,gpu='NVIDIA L20',platform_state=meta['platform_state'],pod_exit_code=meta['pod_exit_code'],
                stdout_sha256=meta['stdout_sha256'],scope='author_protocol_unequal_arms',clean_final_receipt=clean,
                all_author_arms_observed=all_arms,matched_four_arm_comparison=None,sequence_agreement=None,
                model_protocol=notes,workloads=data,
                limitations='Serial arms use different input subsets and output/stop policies. Recompute normally has two rounds and can stop a round early. Output token totals are measured; per-round actual request counts and cross-arm token parity are not. This is not a same-input four-arm speedup.')
    if isolated:
        result['isolated_mode']=isolated[0]
        result['selected_author_arms_complete']=clean and all(set(w)==observed_arms and all(a['author_scope_complete'] for a in w.values()) for w in data.values())
        if result['selected_author_arms_complete']:
            result['source']='independent_measurement'
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('stdout','metadata','output'):p.add_argument(arg,type=Path)
    a=p.parse_args(); x=extract(a.stdout.read_bytes(),json.loads(a.metadata.read_text()))
    with a.output.open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__':main()
