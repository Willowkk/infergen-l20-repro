#!/usr/bin/env python3
"""Join the local registry and independent CPU receipts with separately labeled reference data."""
import argparse
import json
import math
from pathlib import Path
from math import exp, log
from statistics import median

BASE='e2a69855bb0de3663abef45b182dbc20e01dac01'
PAPER='https://arxiv.org/html/2612.18018v1'
UPSTREAM=f'https://github.com/Sunt-ing/InferGen/blob/{BASE}/paper-repro/results/'
P5=dict(zip(('Qwen3-8B','Qwen3-30B-A3B','Qwen3.5-4B','Zamba2-2.7B','LFM2-2.6B','Gemma3n-E2B','Ouro-2.6B','NanoGPT41','NanoGPT85'),
            ((6.7,7.5),(40.8,15.1),(12.7,14.4),(6.3,12.9),(4.6,5.4),(13.7,10.6),(21.4,26.2),(3.0,3.8),(4.8,4.5))))
P6=dict(zip(tuple(P5)[:6],((.99,1.,1.01),(1.05,1.,1.),(1.03,.97,.98),(1.04,1.,.97),(.97,.99,.98),(1.03,.98,1.03))))
P1={'Qwen3-8B':((50.9,10.8),(194.0,11.9),(1136.9,17.4)), 'LFM2-2.6B':((18.3,4.2),(62.5,4.5),(274.8,6.1))}
P11={'Qwen3-8B':{'vllm':(.99,1.01),'sglang':(1.01,1.00),'transformers':(.99,1.01),'original':(1.01,1.,1.)},
     'LFM2-2.6B':{'vllm':(.97,.98),'sglang':(1.18,1.09),'transformers':(.93,.97),'original':(.98,1.04,1.01)}}
WORKLOADS=('sharegpt','humaneval','govreport')
REPORT='https://github.com/Sunt-ing/InferGen/blob/'+BASE+'/paper-repro/REPRO-REPORT.md'

def build(row, project, receipts, cpu, retention, fig9, cpu_extended, cpu_remaining):
    fig,m,w=row['figure'],row['model'],row['workload']; used=[]
    def author(rel):
        path=receipts/rel
        if path.is_file():
            used.append(UPSTREAM+rel)
            return json.loads(path.read_text())
        return {}
    a=p=n=None; note=row.get('reason') or 'No independent matched measurement; deviation and replication verdict are not estimable.'
    if fig=='table5':
        p=dict(zip(('native_s','vllm_codegen_s'),P5[m])); y=author(f'table5/{m}.json')
        a={k:y.get(k,{}).get('median_total_s') for k in ('native','vllm')}
        if m=='LFM2-2.6B' and row['status']=='Failed':
            note='The verified checkpoint failed to mmap under a 10.5 GiB address-space guard before timing. No valid repeats; physical RSS and uncapped feasibility were not measured.'
        for rel in row['evidence']:
            if not rel.endswith('-table5-observed-memory-02.json'):
                continue
            x=json.loads((project/rel).read_text())
            if (x['upstream_sha'],x['model'],x['valid_timed_rounds'])!=(BASE,m,0):
                raise ValueError(f'Unexpected Table 5 memory observation: {rel}')
            n={'valid_timed_rounds':0,'memory_observations':x['worker_runs']}
            note='Both FP32 workers crossed the designated host safety reserve, based on real available-memory and RSS samples. No timing or uncapped OOM was observed.'
        for rel in row['evidence']:
            if not rel.endswith('-table5-lfm2-stream-load-01.json'):
                continue
            x=json.loads((project/rel).read_text())
            if (m,x['model'],x['source'],x['upstream_sha'],x['dtype'],x['threads'],x['prompt_tokens'],x['model_load_in_timing'])!=(
                    'LFM2-2.6B','LFM2-2.6B','independent_cpu_table5_loader_variant',BASE,'FP32',8,16,False):
                raise ValueError(f'Invalid Table 5 bounded loader experiment: {rel}')
            if [(z['target'],z['round']) for z in x['rows']] != [('native',1),('vllm',1)] or any(
                    z['status']!='host_safety_reserve' or z['returncode']!=-15 or z['timing'] is not None or
                    z['model_load']['unique_fp32_parameter_bytes']!=10277089280 or not z['model_load']['tied_embedding'] for z in x['rows']):
                raise ValueError(f'Bounded loader result not on the verified memory-fence path: {rel}')
            n=n or {};n['supplemental_bounded_fp32_loader']={'evidence':rel,'number_of_accepted_rounds':0,'rows':x['rows'],'scope':x['scope']}
            note+=' A separate bounded loader materialized the full FP32 model in both arms, but both workers crossed the unchanged host reserve before a valid cold-compile result.'
        file_backed_specs={
            'LFM2-2.6B':('lfm2','36ed799f7024ef169ba92ffe184821835e15cc66',266,10277089280,1),
            'Zamba2-2.7B':('zamba2','31afeeac4c66b4851a54290ba57c995a68c87861',531,10648858240,121),
            'Ouro-2.6B':('ouro','1ed04250da1a9936042725d302e81c8fa2ab5abd',533,10671898628,0),
        }
        for rel in row['evidence']:
            if '-file-backed-' not in rel or '-file-backed-io-' in rel or m not in file_backed_specs:
                continue
            family,revision,tensors,parameter_bytes,ties=file_backed_specs[m]
            x=json.loads((project/rel).read_text())
            if x['run_id']!=Path(rel).stem or not x['run_id'].startswith(f'cpu-table5-{family}-file-backed-') or (
                x['model'],x['model_revision'],x['source'],x['upstream_sha'],x['dtype'],x['threads'],x['batch'],x['prompt_tokens'],
                x['model_load_in_timing'],x['weights_file_backed'],x['reserve_kib']) != (
                    m,revision,'independent_cpu_table5_loader_variant',BASE,'FP32',8,1,16,False,True,1536*1024):
                raise ValueError(f'Invalid Table 5 file-backed protocol: {rel}')
            if any(r.get('target') not in ('native','vllm') for r in x['rows']):
                raise ValueError(f'Invalid file-backed arm: {rel}')
            summaries={}; payloads=set()
            for arm in ('native','vllm'):
                trials=[r for r in x['rows'] if r['target']==arm]
                if not 1<=len(trials)<=3 or [r['round'] for r in trials]!=list(range(1,len(trials)+1)):
                    raise ValueError(f'Invalid file-backed attempt sequence: {rel}')
                elapsed=[]
                for i,r in enumerate(trials):
                    if r['status']!='accepted':
                        if r['timing'] is not None or i!=len(trials)-1:
                            raise ValueError(f'Invalid interrupted file-backed timing: {rel}')
                        continue
                    t=r['timing']; load=r['model_load']
                    if (r['returncode']!=0 or r['safety_trigger_sample_kib'] is not None
                        or r['sampled_min_available_kib']<x['reserve_kib'] or t['ok'] is not True
                        or not math.isfinite(t['total_s']) or t['total_s']<=0
                        or (load['tensors'],load['source_bf16_payload_bytes'],load['unique_fp32_parameter_bytes'])!=(tensors,parameter_bytes//2,parameter_bytes)
                        or load['private_file_backed_fp32'] is not True or load['tied_embedding'] is not bool(ties)
                        or load.get('declared_tied_parameters_verified',1 if family=='lfm2' else None)!=ties
                        or load['rotary_initialized_with_official_constructor'] is not (family in ('lfm2','ouro'))
                        or (family=='ouro' and (load['ouro_author_transformers5_shims'],load['model_layers'],load['model_loops'])!=(True,48,4))):
                        raise ValueError(f'Unverified file-backed observation: {rel}')
                    payloads.add(load['source_payload_sha256'])
                    elapsed.append(t['total_s'])
                summaries[arm]={'seconds':elapsed,'valid_rounds':len(elapsed),'median_s':median(elapsed) if len(elapsed)==3 else None}
            if len(payloads)>1:
                raise ValueError(f'Source checkpoint differs across file-backed rounds: {rel}')
            n=n or {}; n['supplemental_file_backed_fp32_loader']={'evidence':rel,'arms':summaries,'rows':x['rows'],'scope':x['scope']}
            note+=' The separately listed file-backed FP32 results do not replace the standard protocol: page reads can enter timing, and the parameter tensors share one backing storage with disjoint offsets.'
        for rel in row['evidence']:
            if not rel.endswith('-file-backed-io-01.json'):
                continue
            x=json.loads((project/rel).read_text()); parent=(n or {}).get('supplemental_file_backed_fp32_loader')
            if not parent or not all(parent['arms'][arm]['valid_rounds']==3 for arm in ('native','vllm')):
                raise ValueError(f'Missing separate three-round file-backed receipt: {rel}')
            original=json.loads((project/parent['evidence']).read_text())
            fixed=('upstream_sha','benchmark_sha256','model','model_revision','manifest_sha256','torch','transformers',
                   'dtype','batch','threads','prompt_tokens','weights_file_backed','model_load_in_timing','reserve_kib')
            if any(x[k]!=original[k] for k in fixed) or (x['source'],x['requested_rounds'],x['run_id'])!=(
                    'independent_cpu_table5_process_io',1,Path(rel).stem) or not x['process_io_scope']:
                raise ValueError(f'Unexpected process I/O protocol: {rel}')
            if [(r['target'],r['round'],r['status'],r['returncode']) for r in x['rows']]!=[
                    ('native',1,'accepted',0),('vllm',1,'accepted',0)]:
                raise ValueError(f'Process I/O probe was not a complete one-round pair: {rel}')
            validated={}
            for r in x['rows']:
                c=r['post_load_process_counters']; t=r['timing']['total_s']
                old=next(z for z in original['rows'] if z['target']==r['target'])
                if (c.keys()!={'process_read_bytes','process_write_bytes','minor_faults','major_faults'}
                    or any(type(v) is not int or v<0 for v in c.values()) or r['timing']['ok'] is not True or not math.isfinite(t) or t<=0
                    or r['model_load']!=old['model_load'] or r['safety_trigger_sample_kib'] is not None or r['sampled_min_available_kib']<x['reserve_kib']):
                    raise ValueError(f'Invalid or mismatched process I/O observations: {rel}')
                validated[r['target']]=dict(outer_window_counts=c,benchmark_seconds=t)
            n['supplemental_post_load_process_io']={'evidence':rel,'arms':validated,'scope':x['process_io_scope']}
            note+=' The single extra observation measures Linux process-attributed activity, not bytes of any particular model file or a breakdown of elapsed time.'
        if m in cpu['table5']:
            rounds={k:[r['total_s'] for r in rr if r['ok']] for k,rr in cpu['table5'][m].items()}
            n={k:{'seconds':v,'median':median(v) if len(v)>=3 else None} for k,v in rounds.items()}
            mapping={'native':'native_s','vllm':'vllm_codegen_s'}
            for key, result in n.items():
                mid=result['median']
                result['delta_vs_paper_pct']=round((mid/p[mapping[key]]-1)*100,2) if mid is not None else None
                result['delta_vs_author_archive_pct']=round((mid/a[key]-1)*100,2) if mid is not None and a[key] else None
            note='Both code-generation paths ran with three cold processes. The author’s archived vLLM render/validation segment differs; no controlled attribution.'
        for rel in row['evidence']:
            if not rel.endswith('-table5-export-stage-01.json'):
                continue
            x=json.loads((project/rel).read_text())
            if (x['upstream_sha'],x['source'],x['threads'],x['batch'],x['prompt_tokens'],x['seed'],x['fresh_process_and_cache'],x['model_load_in_timing']) != (BASE,'independent_cpu_diagnostic',8,1,16,42,True,False):
                raise ValueError(f'Invalid Table 5 diagnostic protocol: {rel}')
            trials=[r for r in x['rounds'] if r['model']==m]
            if [r['round'] for r in trials]!=[1,2,3] or any(
                not r['upstream_reported']['ok'] or r['upstream_reported']['cap_s']!=0
                or r['actual_driver_export_calls']!=len(r['actual_driver_export_s'])
                or not 0<sum(r['actual_driver_export_s'])==r['actual_driver_export_total_s']<=r['upstream_reported']['lower_s']+.000501
                for r in trials):
                raise ValueError(f'Invalid nested export observations: {rel}')
            n['supplemental_vllm_stage_diagnostic']={'evidence':rel,'median_driver_export_s':median(r['actual_driver_export_total_s'] for r in trials),
               'median_render_validate_s':median(r['upstream_reported']['render_validate_s'] for r in trials),
               'median_codegen_total_s':median(r['upstream_reported']['total_s'] for r in trials),'upstream_reported_capture_s':0,
               'limitations':x['limitations']}
    elif fig=='fig6':
        p={'ratio':P6[m][WORKLOADS.index(w)]}; y=author(f'fig6/{m}.json')
        a={k:y.get(k,{}).get('workloads',{}).get(w,{}).get('median_tok_s') for k in ('native_vllm','infergen_vllm')}
        a['ratio']=y.get('ratio_infergen_vs_native',{}).get(w)
        attempts=[]
        pairs={'target': [], 'compatibility': []}
        interrupted=[]
        pair_runs=set()
        for rel in row['evidence']:
            if rel.endswith('-interrupted.json'):
                x=json.loads((project/rel).read_text())
                if ((x['upstream_sha'],x['model'],x['source']) != (BASE,m,'independent_attempt')
                        or x['environment'] not in pairs or x['pod_exit_code']==0
                        or x['matched_pair_ratio'] is not None or x['greedy_agreement'] is not None):
                    raise ValueError(f'Invalid interrupted Figure 6 receipt: {rel}')
                # Some attempts terminate at model loading before either timed arm exists.
                observed = x.get('workloads', {}).get(w)
                if observed is None and x.get('valid_timed_rounds') != 0:
                    raise ValueError(f'Missing Figure 6 observations: {rel}')
                reason = x.get('termination') or x.get('failure')
                if not reason:
                    raise ValueError(f'Missing Figure 6 termination reason: {rel}')
                interrupted.append({'evidence':rel,'run_id':x['run_id'],'pod_exit_code':x['pod_exit_code'],
                                    'environment':x['environment'],'termination':reason,'observed':observed})
                continue
            if rel.endswith('-pair.json'):
                from archive_fig6_pair import ARMS, WORKLOADS as SHAPES, measurement
                x=json.loads((project/rel).read_text())
                if (x['upstream_sha'], x['model'], x['workload'], x['source']) != (BASE,m,w,'independent_measurement'):
                    raise ValueError(f'Figure 6 pair does not match registry: {rel}')
                if x['run_id'] in pair_runs or x['same_worker_verified'] is not True or x['pod_exit_code'] != 0 or 'figure11_l20_kv_budget_bytes' in x['configuration']:
                    raise ValueError(f'Duplicate, invalid or fixed-budget Figure 6 pair: {rel}')
                pair_runs.add(x['run_id'])
                native, generated = (measurement(x[k], *SHAPES[w]) for k in ARMS)
                ratio = generated['median_tok_s']/native['median_tok_s']
                if (native['prompt_token_sha256'],native['input_tokens']) != (generated['prompt_token_sha256'],generated['input_tokens']) or abs(x['matched_pair_ratio']-ratio)>1e-8:
                    raise ValueError(f'Invalid pairing or ratio: {rel}')
                # These are separate arm medians, not a median of matched rounds.
                # Under EOS stopping a faster batch need not generate as many tokens.
                med_seconds = [median(v['round_wall_s']) for v in (native,generated)]
                med_tokens = [median(v['round_out_tokens']) for v in (native,generated)]
                observed_work = {
                    'native_batch_median_s': med_seconds[0], 'generated_batch_median_s': med_seconds[1],
                    'generated_batch_wall_change_pct': (med_seconds[1]/med_seconds[0]-1)*100,
                    'native_median_output_tokens': med_tokens[0], 'generated_median_output_tokens': med_tokens[1],
                    'generated_output_count_change_pct': (med_tokens[1]/med_tokens[0]-1)*100,
                    'native_output_count_constant_across_timed_rounds': len(set(native['round_out_tokens'])) == 1,
                    'generated_output_count_constant_across_timed_rounds': len(set(generated['round_out_tokens'])) == 1,
                    'scope': 'Independent medians and token-count stability, not token equality or a fixed-output latency comparison.',
                }
                pairs[x['environment']].append({'evidence':rel, **x, 'observed_work':observed_work,
                    'ratio_delta_vs_paper_pct':round((ratio/p['ratio']-1)*100,2),
                    'ratio_delta_vs_author_pct':round((ratio/a['ratio']-1)*100,2) if a['ratio'] else None})
                continue
            if not rel.endswith('-partial.json'):
                continue
            x=json.loads((project/rel).read_text())
            if x.get('upstream_sha')!=BASE or x.get('model')!=m or x.get('workload')!=w:
                raise ValueError(f'Figure 6 receipt does not match registry: {rel}')
            native=x['native_vllm']; generated=x['infergen_vllm']; ts=native['round_s']; counts=native['round_output_tokens']; rates=native['round_tok_s']
            if not (len(ts)==len(counts)==len(rates)>=3 and all(t>0 for t in ts) and all(c>0 for c in counts) and median(rates)==native['median_tok_s'] and all(abs(c/t-r)<.02 for t,c,r in zip(ts,counts,rates)) and generated['valid_timed_rounds']==0 and x['matched_pair_ratio'] is None and x['greedy_agreement'] is None):
                raise ValueError(f'Invalid single-arm receipt: {rel}')
            attempts.append({'run_id':x['run_id'],'evidence':rel,'native_vllm':native,'infergen_vllm':generated})
        if attempts:
            n={'target_stack_pair':None,'compatibility_attempts':attempts,'matched_pair_ratio':None,'greedy_agreement':None}
            note='Single-arm compatibility data only. The paper and author paired ratios cannot be compared to it. No across-run pairing or strict Figure 6 result.'
        if any(pairs.values()):
            n={'target_stack_pairs':pairs['target'],'compatibility_stack_pairs':pairs['compatibility'],
               'compatibility_attempts':attempts}
            note=('Target-stack matched L20 measurements are available; cross-hardware software and performance differences are not isolated.'
                  if pairs['target'] else 'Same-worker compatibility measurements only; the target software has not been measured.')
            if m=='Qwen3.5-4B':
                if any(v['configuration'].get('qwen35_author_path_asymmetry') is not True for pset in pairs.values() for v in pset):
                    raise ValueError('Qwen3.5 architecture-path asymmetry must be disclosed')
                note+=' The published protocol compares a multimodal native path with a text-only generated path (312 excluded keys); not a like-for-like performance ablation.'
            if m=='Gemma3n-E2B':
                if any(v['configuration'].get('gemma3n_shared_kv_unused_keys_sha256')!='3af234267719dd1d5560b77f21e2b9718b2c8b6728e42cd201c1df7192c9778e' or v['infergen_vllm']['required_unused_checkpoint_keys_count']!=30 for pset in pairs.values() for v in pset):
                    raise ValueError('Gemma3n shared-KV checkpoint key evidence is required')
                note+=' The 30 unused keys are checkpoint entries for the actual ten shared-KV layers, not a vision/text path replacement.'
        if any(pairs.values()):
            from archive_fig6_pair import file_sha
            accepted={x['run_id']:x for cohort in pairs.values() for x in cohort}
            divergence_keys=('overlapping_token_divergences','strict_prefix_only_differences',
                             'generated_output_shorter','generated_output_longer','same_output_length','both_reach_output_cap')
            for rel in row['evidence']:
                if not rel.endswith('-divergence.json'):
                    continue
                rec=json.loads((project/rel).read_text())
                match=accepted.get(rec.get('pair_run_id'))
                if (match is None or 'hash_bound_first_round_divergence' in match or
                        (rec['source'],rec['model'],rec['workload'],rec['environment'],rec['accepted_pair_sha256']) !=
                        ('derived_from_independent_greedy_outputs',m,w,match['environment'],file_sha(project/match['evidence']))):
                    raise ValueError(f'Figure 6 divergence is not bound to one accepted pair: {rel}')
                c=rec['counts']; baseline=match['greedy_agreement']; requests=baseline['requests']
                if (any(c[k]!=baseline[k] for k in ('requests','first_token_matches','exact_sequence_matches','token_round')) or
                        abs(c['mean_prefix_match_ratio']-baseline['mean_prefix_match_ratio'])>1e-6 or
                        any(type(c[k]) is not int or not 0<=c[k]<=requests for k in divergence_keys) or
                        sum(c[k] for k in divergence_keys[:2]) != requests-c['exact_sequence_matches'] or
                        sum(c[k] for k in divergence_keys[2:5]) != requests or
                        c['strict_prefix_only_differences']>c['generated_output_shorter']+c['generated_output_longer'] or
                        requests-c['first_token_matches']>c['overlapping_token_divergences']):
                    raise ValueError(f'Figure 6 divergence partition does not match the paired outputs: {rel}')
                match['hash_bound_first_round_divergence']={'evidence':rel,'accepted_pair_sha256':rec['accepted_pair_sha256'],**c}
        if pairs['target']:
            from archive_fig6_pair import file_sha
            by_run={x['run_id']:x for x in pairs['target']}
            for rel in row['evidence']:
                if rel.endswith('-sampled-resources.json'):
                    rec=json.loads((project/rel).read_text()); matched=by_run.get(rec['run_id'])
                    if (matched is None or matched.get('sampled_resources') or
                            (rec['source'],rec['upstream_sha'],rec['model'],rec['workload'],rec['accepted_pair_sha256']) !=
                            ('sampled_independent_worker_telemetry',BASE,m,w,file_sha(project/matched['evidence'])) or
                            rec['whole_run_or_instantaneous_peak'] is not False or set(rec['arms'])!=set(ARMS)):
                        raise ValueError(f'Unbound Figure 6 resource samples: {rel}')
                    for arm in rec['arms'].values():
                        for series in arm['metrics'].values():
                            samples=series['relative_second_and_bytes']
                            if (len(samples)!=series['sample_count'] or len(samples)<3 or
                                    max(v for _,v in samples)!=series['peak_sample_bytes'] or
                                    any(not (0<t<arm['window_duration_s'] and math.isfinite(v) and v>=0) for t,v in samples)):
                                raise ValueError(f'Inconsistent Figure 6 resource samples: {rel}')
                    matched['sampled_resources']={'evidence':rel,**rec}
                    continue
                if not rel.endswith('-startup.json'):
                    continue
                rec=json.loads((project/rel).read_text())
                pair=by_run[rec['run_id']]
                if (rec['upstream_sha'],rec['model'],rec['workload'],rec['environment'],rec['accepted_pair_sha256']) != (
                    BASE,m,w,'target',file_sha(project/pair['evidence'])):
                    raise ValueError(f'Unbound Figure 6 startup evidence: {rel}')
                if rec['source']=='derived_from_independent_terminal_stdout':
                    if rec['private_stdout_sha256']!=pair['terminal']['private_stdout_sha256']:
                        raise ValueError(f'Unbound Figure 6 stdout: {rel}')
                elif rec['source']=='derived_from_independent_terminal_tls':
                    binding=rec['terminal_binding']
                    keys=('pod_exit_code','business_exit','rounds_matched_per_arm','resets_matched_per_arm',
                          'embedded_receipts_matched','private_bundle_hash_matches')
                    digest=rec['private_tls_archive_sha256']
                    if (tuple(binding[k] for k in keys)!=(0,0,3,4,3,5) or pair['gpus']!=1
                        or binding['clock_encoding'] not in ('standard_utc','epoch_milliseconds_rendered_as_seconds_corrected')
                        or binding['staging_log_style']!=('legacy_weight_checksum' if m=='LFM2-2.6B' and w in ('sharegpt','humaneval') else 'snapshot_verified')
                        or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest)):
                        raise ValueError(f'Unverified Figure 6 terminal log binding: {rel}')
                else:
                    raise ValueError(f'Unknown startup evidence source: {rel}')
                if 'startup_observation' in pair:
                    raise ValueError(f'Duplicate Figure 6 startup evidence: {rel}')
                pair['startup_observation']={'evidence':rel, **rec}
        if interrupted:
            if n is None:
                n={'target_stack_pairs':[],'compatibility_stack_pairs':[]}
            for scope in pairs:
                matching = [item for item in interrupted if item['environment'] == scope]
                if matching:
                    n[f'interrupted_{scope}_attempts'] = matching
            if not any(pairs.values()):
                note='A run ended before the matched-pair gate. The logged rounds are observations, not a throughput ratio or token-agreement result.'
        target_diagnostics=[]
        for rel in row['evidence']:
            if not rel.endswith('-diagnostic.json'):
                continue
            x=json.loads((project/rel).read_text())
            if (x.get('source'),x.get('environment'))!=('independent_attempt','target'):
                continue
            payload={k:x[k] for k in ('rounds','trials') if k in x}
            if payload:
                if (x.get('upstream_sha'),x.get('model'),x.get('workload'))!=(BASE,m,w):
                    raise ValueError(f'Invalid target Figure 6 diagnostic identity: {rel}')
                if not x.get('pod_exit_code',x.get('pod_exit_final')) or x.get('matched_pair_ratio') is not None:
                    raise ValueError(f'Invalid target Figure 6 interrupted rounds: {rel}')
                target_diagnostics.append({'evidence':rel,'run_id':x['run_id'],**payload})
        if target_diagnostics:
            if n is None:
                n={'target_stack_pairs':[],'compatibility_stack_pairs':[]}
            n['interrupted_target_attempts']=target_diagnostics
            if not any(pairs.values()):
                note='Target-stack GPU rounds were observed before interruption, but do not form an accepted same-trial matched pair. No throughput ratio or token agreement is inferred.'
    elif fig=='table1-fig8ab':
        L=w.rsplit('-',1)[1]; p=dict(zip(('recompute_s','incremental_s'),P1[m][('512','2048','8192').index(L)]))
        y=author(f'table1_fig8/{m}-recompute.json'); z=author(f'table1_fig8/{m}-inc-and-fig8'+('c' if m=='Qwen3-8B' else 'd')+'.json')
        a={'recompute':y.get('recompute_torch_compile',{}).get(L),'incremental':z['table1_and_fig8ab']['infergen_incremental_native'].get(L)}
        pairs={'compatibility_stack_pairs': [], 'target_stack_pairs': []}
        partial_target={}
        for rel in row['evidence']:
            x=json.loads((project/rel).read_text())
            if (x.get('source'),x.get('environment'),x.get('model'),x.get('input_tokens'),x.get('platform_state')) == (
                    'independent_attempt','target',m,int(L),'failed') and 'recompute_rounds' in x:
                rounds=x['recompute_rounds']
                incremental=x.get('incremental_rounds',[])
                if (x.get('paired_ratio') is not None or x.get('matched_pair_ratio') is not None
                    or x['incremental_timed_rounds'] != len(incremental) or not rounds
                    or any(len(arm)>3 or any(type(q['round']) is not int or q['round']!=i or not math.isfinite(q['wall_s']) or
                         q['wall_s']<=0 for i,q in enumerate(arm,1)) for arm in (rounds,incremental))
                    or (incremental and (x['pod_exit_code']!=1 or x.get('valid_timed_rounds')!=len(rounds)+len(incremental)))):
                    raise ValueError(f'Invalid partial Table 1 target run: {rel}')
                partial_target[x['run_id']]={'evidence':rel,'recompute_rounds':rounds,'incremental_timed_rounds':len(incremental),
                                            'matched_pair_ratio':None,'termination':x['diagnosis']}
                if incremental: partial_target[x['run_id']]['incremental_rounds']=incremental
                continue
            kind=x.get('kind')
            if (kind not in ('legacy_stack_table1_protocol', 'target_stack_table1_protocol') or
                    x.get('paired_ratio') is None or not all(x.get('rounds',{}).get(k)==3 for k in
                        ('recompute_torch_compile','infergen_incremental_native'))):
                continue
            if (x['upstream_sha'], x.get('model','LFM2-2.6B'), x['inputs'], x['gpu']) != (
                    BASE, m, {'requests':8, 'prompt_tokens':int(L), 'output_tokens':128, 'batch':1, 'dtype':'BF16'}, 'NVIDIA L20'):
                raise ValueError(f'Table 1 receipt does not match registry: {rel}')
            target=kind=='target_stack_table1_protocol'
            if target and (x.get('pod_exit_code') != 0 or x.get('torch') != '2.14.0+cu130'
                           or x.get('transformers') != '5.22.2' or x.get('cuda') != '13.0'
                           or not x.get('python','').startswith('3.12.')):
                raise ValueError(f'Table 1 target software or exit mismatch: {rel}')
            result=x['reference_result']; rec=result['recompute_torch_compile'][L]; inc=result['infergen_incremental_native'][L]
            if not all(len(q['round_latency_s'])==3 and all(t>0 for t in q['round_latency_s'])
                       and abs(median(q['round_latency_s'])-q['median_latency_s'])<1e-8 for q in (rec,inc)):
                raise ValueError(f'Invalid Table 1 rounds: {rel}')
            if abs(rec['median_latency_s']/inc['median_latency_s']-x['paired_ratio'])>1e-8:
                raise ValueError(f'Invalid Table 1 pair ratio: {rel}')
            bucket='target_stack_pairs' if target else 'compatibility_stack_pairs'
            pairs[bucket].append({'evidence':rel,'run_id':x.get('run_id'),'recompute':rec,'incremental':inc,'paired_ratio':x['paired_ratio'],
                          'upstream_early_stop_disabled':x.get('upstream_early_stop_disabled',False),
                          'arm_order':x.get('arm_order',['recompute_torch_compile','infergen_incremental_native']),
                          'delta_vs_paper_pct':{k:round(100*(v['median_latency_s']/p[k+'_s']-1),2) for k,v in [('recompute',rec),('incremental',inc)]},
                          'delta_vs_author_pct':{k:round(100*(v['median_latency_s']/a[k]['median_latency_s']-1),2) if a[k] else None
                                                 for k,v in [('recompute',rec),('incremental',inc)]}})
        if any(pairs.values()):
            n={'compatibility_stack_only':not bool(pairs['target_stack_pairs']), **pairs}
            note='Three same-worker L20 rounds per arm. Target and compatibility software stacks are separate. Generated token agreement was not recorded; individual hardware and software effects are not isolated.'
        if partial_target:
            n=n or {}
            n['partial_target_attempts']=[{'run_id':run,**attempt} for run,attempt in partial_target.items()]
    elif fig=='fig8cd':
        b=w.rsplit('-b',1)[1]; k='bs'+b; p={'ratio':{('Qwen3-8B','1'):1.34,('Qwen3-8B','16'):7.52,('LFM2-2.6B','1'):1.35,('LFM2-2.6B','16'):9.17}[m,b]}
        y=author(f'table1_fig8/{m}-fig8'+('c' if m=='Qwen3-8B' else 'd')+'.json')['fig8cd_kernel_ablation']
        a={'off_hf':y['off_hf_dynamic_cache_eager'][k], 'on_vllm':y['on_infergen_vllm_eager'][k],
           'proxy_speedup': y.get('speedup_'+k)};note='Published Off arm is HF DynamicCache; not a strict within-vLLM ablation. No independent result.'
        proxies={'target':[], 'compatibility':[]}
        for rel in row['evidence']:
            if '-fig8cd-proxy-' not in rel or not rel.endswith('-pair.json'):
                continue
            x=json.loads((project/rel).read_text()); z=x['batch'][b]
            if (x['upstream_sha'],x['model'],x['pod_exit_code'],x['comparison'],x['same_worker']) != (BASE,m,0,'cross_framework_proxy',True) or x['environment'] not in proxies:
                raise ValueError(f'Invalid Figure 8 proxy: {rel}')
            for arm in ('hf_dynamic_cache','infergen_vllm'):
                times=z[arm]['round_latency_s']
                if len(times)!=3 or any(not math.isfinite(t) or t<=0 for t in times) or median(times)!=z[arm]['median_latency_s']:
                    raise ValueError(f'Invalid Figure 8 proxy rounds: {rel}')
            expected=z['hf_dynamic_cache']['median_latency_s']/z['infergen_vllm']['median_latency_s']
            if not math.isclose(expected,z['proxy_speedup'],rel_tol=1e-8):
                raise ValueError(f'Invalid Figure 8 proxy ratio: {rel}')
            proxies[x['environment']].append({'evidence':rel,'run_id':x['run_id'],**z})
        if any(proxies.values()):
            n={'target_cross_framework_proxies':proxies['target'], 'compatibility_cross_framework_proxies':proxies['compatibility']}
            note='Independent cross-framework proxy, three rounds per arm. Framework and scheduling effects were not isolated; no same-engine numerical or kernel-only conclusion.'
    elif fig=='fig7':
        y=author(f'fig7/{m}.json'); a={k:v.get(w) for k,v in y.get('systems',{}).items() if isinstance(v,dict)}
        if m.startswith('Ouro'): author(f'fig7/{m}-native.json')
        note='Compare matching workload sizes, stop conditions and checkpoint topology before attributing differences. No independent matched four-arm timing.'
        native_only=[]
        for rel in row['evidence']:
            if not rel.endswith('-native-only.json'):
                continue
            record=json.loads((project/rel).read_text())
            v=record['infergen_native'][w]
            rounds=v['rounds']
            if (record['upstream_sha'],record['source'],record['environment'],record['model'],record['gpu'],record['pod_exit_code'],
                    record['infergen_vllm_valid_rounds'],record['matched_pair_ratio']) != (BASE,'independent_attempt','target',m,'NVIDIA L20',1,0,None):
                raise ValueError(f'Invalid Figure 7 native-only identity: {rel}')
            if [x['round'] for x in rounds]!=[1,2,3] or v['median_tok_s']!=median(x['tok_s'] for x in rounds):
                raise ValueError(f'Invalid Figure 7 native-only rounds: {rel}')
            native_only.append({'evidence':rel,'run_id':record['run_id'],'scope':record['scope'],'emitted_vllm_failure':record['failure'],**v})
        if native_only:
            n={'target_native_only_diagnostics':native_only,'matched_pair_ratio':None,'matched_four_arm_comparison':None}
            note='The original Native-only attempt did not complete the generated vLLM arm. Its first observation may include startup.'
        for rel in row['evidence']:
            if not rel.endswith('-generated-diagnostic.json'):
                continue
            x = json.loads((project/rel).read_text())
            if (x['upstream_sha'],x['model'],x['source'],x['scope'],x['pod_exit_code']) != (BASE,m,'independent_measurement','two generated arms, vocabulary-aligned diagnostic',0):
                raise ValueError(f'Invalid Figure 7 generated diagnostic: {rel}')
            arms = x['workloads'][w]
            if set(arms) != {'infergen_native','infergen_vllm'} or any([t['round'] for t in z['rounds']] != [1,2,3] for z in arms.values()):
                raise ValueError(f'Incomplete Figure 7 generated diagnostic: {rel}')
            n = n or {}
            n.setdefault('target_two_generated_arm_diagnostics', []).append({'evidence':rel,'run_id':x['run_id'],'arms':arms,'limitations':x['limitations']})
            n.update(matched_pair_ratio=None, matched_four_arm_comparison=None)
            note='Vocabulary-aligned run measured both generated paths but not recompute or handwritten. Warmup, output counts and sequence equivalence preclude a controlled speedup claim.'
        for rel in row['evidence']:
            if not rel.endswith('-nanogpt-window-decode-01.json'):
                continue
            x=json.loads((project/rel).read_text()); cohort=[q for q in x['rows'] if q['model']==m]
            if (x['upstream_sha'],x['source'],x['dtype'],x['generated_tokens'])!=(BASE,'independent_cpu_model_diagnostic','FP32',8) or [q['input_tokens'] for q in cohort]!=[127,128,129,256,1025]:
                raise ValueError(f'Invalid CPU multi-step NanoGPT diagnostic: {rel}')
            n=n or {};n['cpu_synthetic_multistep_diagnostic']={'evidence':rel,'scope':x['scope'],'rows':cohort}
        for rel in row['evidence']:
            if not rel.endswith('-author-protocol.json'):
                continue
            x=json.loads((project/rel).read_text())
            if (x['upstream_sha'],x['model'],x['environment'],x['scope'],x['matched_four_arm_comparison']) != (BASE,m,'target','author_protocol_unequal_arms',None):
                raise ValueError(f'Invalid Figure 7 author protocol receipt: {rel}')
            n=n or {}
            n.setdefault('author_protocol_unequal_arms',[]).append(dict(evidence=rel,run_id=x['run_id'],arms=x['workloads'][w],
                       clean_final_receipt=x['clean_final_receipt'],all_author_arms_observed=x['all_author_arms_observed'],limitations=x['limitations']))
            note='The author-path observations retain unequal request counts and stopping rules; not a matched four-arm speedup.'
    elif fig=='fig9':
        if m=='Qwen3-8B' and w=='sharegpt_3turn': p={'auto_hits':92,'requests':96,'exact_hits':0,'prefill_speedup':1.70}
        y=author(f'fig9/{m}.json')['workloads'][w]
        a={'requests':y['num_requests'],'exact_hits':y['exact_match_hits'],'auto_stats':y['auto_cow_paged']['prefix_stats'],'auto_e2e_s':y['auto_cow_paged']['wall_s'],'no_cache_e2e_s':y['none_paged']['wall_s']}
        note='Author endpoint wall time is not paper prefill time. No independent full-model timing for this row.'
        if m=='LFM2-2.6B' and w in fig9.get('workloads',{}):
            point=fig9['workloads'][w]; auto=point['auto_cow_paged']; base=point['none_paged']
            n={**point,'timed_repeats_per_arm':1,'cuda_compatibility_stack_only':True,
               'auto_vs_no_cache_e2e_delta_pct':round((auto['wall_s']/base['wall_s']-1)*100,2),
               'auto_vs_author_e2e_delta_pct':round((auto['wall_s']/a['auto_e2e_s']-1)*100,2),
               'auto_vs_author_hit_delta':auto['prefix_stats']['hits']-a['auto_stats']['hits']}
            note='Partial: one timed run per arm on L20 with confirmed Rust scheduling. Count and endpoint wall time are comparable to the author archive as reported, not a matched paper prefill comparison. ShareGPT token counts differ; hardware and software effects are not isolated. The dense arm changes both cache and layout.'
        repeats=[]
        slot_trials=[]
        for rel in row['evidence']:
            if not rel.endswith('-repeated.json'):
                continue
            x=json.loads((project/rel).read_text())
            if (x['upstream_sha'],x['model'],x['source'],x['timed_repeats_per_arm'],x['pod_exit_code']) != (BASE,m,'independent_measurement',3,0):
                raise ValueError(f'Figure 9 repeated receipt does not match registry: {rel}')
            v=x['workloads'][w]
            if set(v['arms']) != {'none_paged','auto_cow_paged','none_dense_copy'} or any(len(z)!=3 for z in v['arms'].values()):
                raise ValueError(f'Figure 9 incomplete repeats: {rel}')
            assigned=x.get('snapshot_slot_intervention')
            if assigned is not None:
                if m!='LFM2-2.6B' or assigned not in (32,128) or x.get('comparison_scope')!='supplemental_snapshot_sensitivity' or any(z['backing']['snapshot_slots']!=assigned for z in v['arms']['auto_cow_paged']):
                    raise ValueError(f'Invalid snapshot intervention: {rel}')
                slot_trials.append({'evidence':rel,'run_id':x['run_id'],'snapshot_slots':assigned,'torch':x['torch'],
                                    'transformers':x['transformers'],'kv_planner_budget_bytes':x['kv_planner_budget_bytes'],**v})
                continue
            author_delta = (a['auto_e2e_s'] / a['no_cache_e2e_s'] - 1) * 100
            observed_delta = v['auto_vs_no_cache_wall_delta_pct']
            repeats.append({'evidence':rel,'run_id':x['run_id'],'kv_planner_budget_bytes':x['kv_planner_budget_bytes'],
                            'torch':x['torch'],'transformers':x['transformers'],**v,
                            'author_auto_vs_no_cache_e2e_delta_pct':author_delta,
                            'independent_minus_author_e2e_delta_percentage_points':observed_delta-author_delta,
                            'auto_request_hits_by_round':[z['cache_counters']['hits'] for z in v['arms']['auto_cow_paged']]})
        if repeats:
            n={'prior_single_round_compatibility':n,'instrumented_repeated_attempts':repeats}
            note='The instrumented repeats are separate from original runs. Their active KV planner cap is not a total memory cap; copy bytes cover the snapshot helper only. Endpoint time is not Prefill time and no storage device I/O was measured.'
        if slot_trials:
            n = n or {}
            n['supplemental_snapshot_sensitivity'] = slot_trials
        for rel in row['evidence']:
            if '-fig9-phase-slots-' not in rel and '-fig9-phase-default-' not in rel:
                continue
            x = json.loads((project/rel).read_text())
            hybrid = m=='LFM2-2.6B'
            scope = 'supplemental_phase_and_snapshot_intervention' if hybrid else 'supplemental_phase_default_capacity'
            if (x['upstream_sha'],x['model'],x['source'],x['scope'],x['pod_exit_code']) != (BASE,m,'independent_measurement',scope,0):
                raise ValueError(f'Invalid Figure 9 phase intervention: {rel}')
            order = [(1,32),(1,128),(2,128),(2,32),(3,32),(3,128)] if hybrid else [(i,None) for i in (1,2,3)]
            if [(z['repeat'],z['snapshot_slots']) for z in x['cohorts']] != order:
                raise ValueError(f'Incomplete Figure 9 phase intervention: {rel}')
            n = n or {}
            n[scope] = {'evidence':rel,'run_id':x['run_id'],'summary':x['summary'][w],'limitations':x['limitations']}
        for rel in row['evidence']:
            if not rel.endswith('-fig9-prefix-01.json'):
                continue
            x=json.loads((project/rel).read_text())
            if (x['upstream_sha'],x['model'],x['source'],x['page_tokens']) != (BASE,m,'independent_cpu_tokenizer_trace',16):
                raise ValueError(f'Figure 9 input analysis does not match registry: {rel}')
            n = n or {}
            n['cpu_input_analysis']={'evidence':rel,'scope':x['scope'],**x['workloads'][w]}
        for rel in row['evidence']:
            if not rel.endswith('-fig9-lfm2-snapshot-copy-01.json'):
                continue
            x=json.loads((project/rel).read_text()); audit=x['snapshot_copy_audit']
            if (m,w,x['upstream_sha'],x['model'],x['requests'],x['dtype'],x['source'],x['platform']) != (
                    'LFM2-2.6B','sharegpt_3turn',BASE,'LiquidAI/LFM2-2.6B',4,'BF16','independent_cpu_model_diagnostic','linux'):
                raise ValueError(f'Invalid Figure 9 CPU copy diagnostic: {rel}')
            counters=x['rows']['auto_cow']['cache_stats']
            for kind,count in (('capture',counters['savepoints_sealed']),('restore',counters['cow_restores'])):
                events=audit['events'][kind]
                observed={'operations':len(events),**{k:sum(e[k] for e in events) for k in ('tensor_copies','payload_bytes')}}
                if observed!=audit['totals'][kind] or len(events)!=count or not all(e['payload_bytes']>0 and e['tensor_copies']>0 for e in events):
                    raise ValueError(f'Inconsistent Fig. 9 snapshot operation tally: {rel}')
            n=n or {}
            n['cpu_full_weight_snapshot_helper']={'evidence':rel,'requests':x['requests'],
                'complete_sequence_matches':x['complete_sequence_matches'],
                'restored_tokens':x['rows']['auto_cow']['phase_counts']['restored_tokens'],
                'totals':audit['totals'],'scope':audit['scope']}
        for rel in row['evidence']:
            if not rel.endswith('-fig9-lfm2-overlap-capacity-controls-02.json'):
                continue
            runs=json.loads((project/rel).read_text())
            if [x['context_capacity_tokens'] for x in runs]!=[96,512]:
                raise ValueError(f'Missing paired prefix capacities: {rel}')
            grouped={}; prompt_hashes={}
            for x in runs:
                ctx=x['context_capacity_tokens']
                if (m,w,x['source'],x['upstream_sha'],x['model'],x['dtype'],x['requests_per_control'],x['input_tokens_per_request'])!=(
                        'LFM2-2.6B','overlap_50','independent_cpu_model_diagnostic',BASE,'LiquidAI/LFM2-2.6B','BF16',4,64):
                    raise ValueError(f'Unexpected full-model prefix-control receipt: {rel}')
                if set(x['controls'])!={'zero_overlap','half_overlap','exact_duplicates'}:
                    raise ValueError(f'Incomplete prefix controls: {rel}')
                groups={}
                for name, group in x['controls'].items():
                    auto=group['arms']['auto_cow']; base=group['arms']['no_cache']; analytical=group['analytical_opportunity']; hits=auto['phase_counts']['restored_tokens']
                    if (auto['phase_counts']['admitted_tokens']!=256 or base['phase_counts']['restored_tokens'] or
                            hits!=auto['cache_stats']['cached_prompt_tokens'] or
                            not 0<=hits<=analytical['block_eligible_tokens'] or (name=='zero_overlap' and hits) or
                            group['input_token_sha256']!=prompt_hashes.setdefault(name,group['input_token_sha256']) or
                            any(s['allocated_kv_blocks']!=ctx//16 for s in (auto,base))):
                        raise ValueError(f'Invalid full-model prefix-control counts: {rel}')
                    groups[name]={'exact_input_repeats':analytical['exact_prior_matches'],'restored_tokens':hits,
                       'allocated_kv_blocks':auto['allocated_kv_blocks'],'block_evictions':auto['cache_stats']['evictions_blocks'],
                       'admitted_tokens':auto['phase_counts']['admitted_tokens'],'actual_hits':auto['cache_stats']['hits'],
                       'complete_output_matches':group['complete_output_matches']}
                grouped[str(ctx)]=groups
            n=n or {};n['cpu_full_weight_overlap_controls']={'evidence':rel,'scope':runs[0]['scope'],'context_capacities':grouped}
    elif fig=='fig10ab':
        b=w.removeprefix('govreport-').removesuffix('mib'); p={'shared_vs_independent_throughput':1.62 if b=='256' else 1.01,'paper_peak_concurrency_ratio':2.0 if b=='256' else 1.53};a=author('fig10/Gemma3n-E2B-shared-kv.json')['budgets'][b+'MiB']
        partial=[]
        for rel in row['evidence']:
            if not rel.endswith('-partial.json'):
                continue
            x=json.loads((project/rel).read_text())
            if (x.get('source'),x.get('environment'))!=('independent_attempt','compatibility'):
                continue
            arms=x['arms']
            if ((x['upstream_sha'],x['model'],x['budget_mib'])!=(BASE,m,int(b)) or not x['pod_exit_code']
                or set(arms)!={'shared_kv','independent_kv'}
                or len({v['prompt_token_sha256'] for v in arms.values()})!=1
                or any(len(v['round_tok_s'])!=3 or v['round_out_tokens']!=[4096]*3
                       or median(v['round_tok_s'])!=v['median_tok_s'] for v in arms.values())
                or abs(x['shared_vs_independent_tok_s']-arms['shared_kv']['median_tok_s']/arms['independent_kv']['median_tok_s'])>1e-8):
                raise ValueError(f'Figure 10 partial does not match registry: {rel}')
            partial.append({'evidence':rel,'run_id':x['run_id'],'arms':arms,'missing':x['missing'],'provisional_shared_vs_independent_ratio':x['shared_vs_independent_tok_s']})
        if partial:
            n={'interrupted_same_worker_observations':partial}
            note='Compatibility attempt timed the two generated arms; the native arm and the clean-exit gate did not complete. No strict three-arm conclusion.'
        for rel in row['evidence']:
            if not rel.endswith('-three-arm.json'):
                continue
            x=json.loads((project/rel).read_text())
            if (x['upstream_sha'],x['model'],x['budget_mib'],x['pod_exit_code'],x['same_worker']) != (BASE,m,int(b),0,True):
                raise ValueError(f'Figure 10 receipt does not match registry: {rel}')
            datum={**x,'evidence':rel,'delta_vs_paper_throughput_pct':round(100*(x['shared_vs_independent_tok_s']/p['shared_vs_independent_throughput']-1),2)}
            if x.get('environment')=='target':
                if (x['versions']['torch'],x['versions']['vllm'])!=('2.14.0+cu130','0.34.0'):
                    raise ValueError(f'Wrong Figure 10 target stack: {rel}')
                n=n or {}
                n.setdefault('target_three_arm',[]).append(datum)
            else:
                target=(n or {}).get('target_three_arm')
                n=datum
                if target:n['target_three_arm']=target
            note='Same-worker L20 comparison, three rounds for each of three arms. Runtime sharing targets validate the switch, not physical addresses. The maximum concurrency in the timing receipt is an engine estimate.'
        for rel in row['evidence']:
            if not rel.endswith('-scheduler-concurrency.json'):
                continue
            trace=json.loads((project/rel).read_text())
            if (trace['upstream_sha'],trace['model'],trace['environment'],trace['scope'],trace['pod_exit_code']) != (
                    BASE,m,'target','observed_scheduler_concurrency_untimed',0):
                raise ValueError(f'Wrong live scheduler measurement: {rel}')
            n=n or {}
            n['target_observed_scheduler_cohorts']={'evidence':rel,'budget_mib':int(b),'arms':trace['budgets'][b],
                                                     'scope':trace['limits']}
            note+=' The separately instrumented target-stack scheduler cohort is untimed and must not be read as another performance repeat.'
    elif fig=='fig10c':
        L=w.rsplit('-',1)[1]; y=author('table1_fig8/LFM2-2.6B-inc-and-fig8d.json'); raw=y['table1_and_fig8ab']['retention_by_length'][L]
        corrected={'512':(52.031,6.28),'2048':(208.031,6.44),'8192':(832.031,6.49)}[L]
        a={'raw':raw,'corrected_report':REPORT,'corrected_full_mib':corrected[0],'corrected_reduction':corrected[1]}
        p={'constant_conv_state_mib':.34,'cache_reduction_range':[6.4,6.5]}
        point=next(x for x in retention['rows'] if x['input_tokens']==int(L)); n={k:point[k] for k in ('bounded_state_bytes','growing_state_bytes','estimated_full_history_bytes','retained_unique_storage_bytes','allocator_peak_bytes')}
        n['estimated_logical_reduction']=n['estimated_full_history_bytes']/(n['bounded_state_bytes']+n['growing_state_bytes'])
        n['bounded_mib_delta_vs_author_rounded']=round(n['bounded_state_bytes']/2**20-raw['bounded_mib'],6)
        note='L20 compatibility-stack prefill. Shape-derived logical retention and corrected counterfactual match the author’s audited BF16 values to rounding. Paper nominal convolution state differs; software/precision/accounting contributions are not isolated. Physical backing storage and allocator peaks are separate, not I/O.'
        for rel in row['evidence']:
            if not rel.endswith('-target-retention.json'):
                continue
            x=json.loads((project/rel).read_text())
            if (x['upstream_sha'],x['source'],x['environment'],x['model'],x['pod_exit_code'],x['observations_per_length']) != (BASE,'independent_measurement','target',m,0,1):
                raise ValueError(f'Invalid Figure 10(c) target state receipt: {rel}')
            z,=[r for r in x['rows'] if r['input_tokens']==int(L)]
            n['target_retention_observation']={'evidence':rel,'run_id':x['run_id'],**{k:z[k] for k in ('bounded_state_bytes','growing_state_bytes','estimated_full_history_bytes','retained_unique_storage_bytes','allocator_peak_bytes')}}
            note+=' Target CUDA 13 additionally verified the same reported byte counts at all lengths, as a single state observation per length, not a throughput or token-parity benchmark.'
    elif fig=='fig11ab-original':
        hw=row['hardware']; suffix={'RTX 5090':'5090','A100 80 GB':'A100','H200':'H200'}[hw];p={'ratio':P11[m]['original'][('RTX 5090','A100 80 GB','H200').index(hw)]}
        y=author(f'fig11/{m}-{suffix}.json'); a={'ratio':y.get('ratio_infergen_vs_native',{}).get(w)} if y else None
    elif fig=='fig11ab-l20-extension':
        note='New hardware point; no paper L20 reference and no independent result. Keep 8 GiB fixed.'
        fixed = []
        for rel in row['evidence']:
            if not rel.startswith('results/l20-fig11ab-') or not rel.endswith('-pair.json'):
                continue
            from archive_fig6_pair import ARMS, WORKLOADS as SHAPES, measurement
            x = json.loads((project/rel).read_text())
            if (x['source'],x['upstream_sha'],x['model'],x['workload'],x['environment'],x['gpus'],
                x['gpu'],x['same_worker_verified'],x['pod_exit_code'],x['configuration'].get('figure11_l20_kv_budget_bytes')) != (
                    'independent_measurement',BASE,m,w,'target',1,'NVIDIA L20',True,0,8*2**30):
                raise ValueError(f'Invalid Figure 11 L20 fixed-KV pair: {rel}')
            native, generated = (measurement(x[arm], *SHAPES[w]) for arm in ARMS)
            if (native['prompt_token_sha256'] != generated['prompt_token_sha256'] or not math.isclose(
                    x['matched_pair_ratio'],generated['median_tok_s']/native['median_tok_s'],rel_tol=1e-10)):
                raise ValueError(f'Invalid Figure 11 L20 result pairing: {rel}')
            fixed.append({'evidence':rel,**x})
        if fixed:
            n={'target_fixed_8gib_pairs':fixed}
            note='New hardware point on one L20, not a replacement for 5090, A100 or H200 measurements.'
    elif fig=='fig11cd':
        w,e=w.split('-',1);p={'ratio':P11[m][e][('sharegpt','govreport').index(w)]}
        if e=='vllm':
            y=author(f'fig6/{m}.json'); a={'ratio':y['ratio_infergen_vs_native'][w]}
            # The authors use these exact Figure 6 runs as the vLLM row of Figure 11(c–d).
            # Link to the already validated artifacts; do not count them as another run.
            source = {r['id']:r for r in json.loads((project/'experiments/experiment_registry.json').read_text())['experiments']}
            src = source[f'fig6-{m.lower()}-{w}']
            reused = build(src,project,receipts,cpu,retention,fig9,cpu_extended,cpu_remaining)['independent']['values'] or {}
            if any(reused.get(k) for k in ('target_stack_pairs','compatibility_stack_pairs')):
                n={'same_runs_as_figure6':src['id'],**{k:reused.get(k,[]) for k in ('target_stack_pairs','compatibility_stack_pairs')}}
                note='The author Figure 11 vLLM row uses the corresponding Figure 6 protocol. Linked independent L20 measurements are the same runs, never a second hardware measurement.'
        else:
            labels=('sglang-native','sglang-infergen') if e=='sglang' else ('hf-native','hf-infergen-sdpa')
            values=[author(f'fig11/{m}-{n}.json')['workloads'][w]['median_tok_s'] for n in labels]; a={'native_tok_s':values[0],'infergen_tok_s':values[1],'ratio':values[1]/values[0] if values[0] else None}
        for rel in row['evidence']:
            if not rel.startswith('results/l20-fig11cd-') or not rel.endswith('-pair.json'):
                continue
            x=json.loads((project/rel).read_text())
            if (x['upstream_sha'],x['model'],x['workload'],x['engine'],x['pod_exit_code'],x['same_worker_verified']) != (BASE,m,w,e,0,True):
                raise ValueError(f'Invalid Figure 11 engine pair: {rel}')
            ratio=x['matched_pair_ratio']
            if e=='sglang':
                from archive_fig11_sglang import check_pair
                check_pair(x,w)
                if x['environment']!='target' or not math.isclose(ratio,x['throughput_ratio'],rel_tol=1e-12):
                    raise ValueError(f'Invalid SGLang runtime label or ratio: {rel}')
                n=n or {}
                n.setdefault('target_pairs',[]).append({**x,'evidence':rel,'delta_vs_paper_pct':round((ratio/p['ratio']-1)*100,2)})
                note='Same-worker SGLang using the isolated target stack, confirmed cache resets and actual generated forward; greedy sequence comparison uses the first timed round only.'
                continue
            for arm in ('native_hf','infergen_hf'):
                arm_data=x[arm]
                if len(arm_data['round_tok_s']) != 3 or median(arm_data['round_tok_s']) != arm_data['median_tok_s']:
                    raise ValueError(f'Invalid Figure 11 arm: {rel}')
            if abs(ratio-x['infergen_hf']['median_tok_s']/x['native_hf']['median_tok_s'])>1e-8:
                raise ValueError(f'Invalid Figure 11 paired ratio: {rel}')
            if n is None:
                n={}
            scope=x['environment']
            if scope not in ('target','compatibility') or (scope=='target' and (x['torch'],x['transformers'])!=('2.14.0+cu130','5.22.2')):
                raise ValueError(f'Invalid Figure 11 runtime classification: {rel}')
            n.setdefault(scope+'_pairs',[]).append({**x,'evidence':rel,'delta_vs_paper_pct':round((ratio/p['ratio']-1)*100,2)})
            note='Same-worker measurement using the author workload subset. Target and compatibility stacks are separate. Requested SDPA is recorded; kernel dispatch and token equality were not measured.'
    elif fig=='sec74':
        p={'model_families':186,'derived':149,'relative_tolerance':1e-4}; a=author('sec74_sample_audit.json'); n=cpu['section74'];note='Only the 12 fixtures were rerun. Two Replay rows are not derived plans; rejected non-causal fixtures have no comparable numeric results.'
    elif fig=='mechanism':
        entry=next((r for r in cpu['status'] if r['case']==w),None);n={'exit_code':entry['exit_code']} if entry else None
        if w=='paper_ablations_cpu': n['cases']=cpu['mechanism_cases']
        if w=='cpu_regression':
            n['regression']=cpu['regression']
            if cpu_extended:
                n['suppl_regression']=cpu_extended
                n['distinct_suite_rows_tested']=cpu['regression']['suites']+len(cpu_extended['suite_rows'])
                if cpu_remaining:
                    n['remaining_regression']=cpu_remaining
                    n['distinct_suite_rows_tested']+=len(cpu_remaining['new_suite_rows'])
                    assert n['distinct_suite_rows_tested']==cpu_remaining['cumulative_required_suite_rows']
        p={'kind':'fixture or functional invariant, not throughput'};note='Successful fixture tests support the corresponding semantics on their tested CPU configurations.' if n and n['exit_code']==0 else note
    return {'id':row['id'],'status':row['status'],'paper':{'reference':PAPER,'values':p},'author':{'references':used or [REPORT],'values':a},'independent':{'evidence':row['evidence'],'values':n},'interpretation':note}


def figure6_coverage(comparisons):
    ids = {row['id'] for row in comparisons if row['id'].startswith('fig6-')}
    unions = set()
    coverage = {}
    for scope in ('target', 'compatibility'):
        # Prefer the latest registered clean pair per model/workload so a rerun
        # does not silently increase the denominator or double-weight a model.
        ratios = {}
        controlled = {}
        agreement_rows = []
        symmetric_agreement_rows = []
        overlap_rows = []
        for row in comparisons:
            if row['id'] not in ids:
                continue
            paired = (row['independent']['values'] or {}).get(scope+'_stack_pairs', [])
            if paired:
                last=paired[-1]
                ratios[row['id']] = last['matched_pair_ratio']
                match=last['greedy_agreement']; requests, first, exact=(match[k] for k in ('requests','first_token_matches','exact_sequence_matches'))
                prefix=match['mean_prefix_match_ratio']
                if not (match['token_round']==1 and all(type(k) is int for k in (requests,first,exact))
                        and 0<=exact<=first<=requests and requests>0 and 0<=prefix<=1):
                    raise ValueError(f'Invalid first-round Figure 6 agreement: {row["id"]}')
                agreement_rows.append((requests,first,exact,prefix))
                if 'hash_bound_first_round_divergence' in last:
                    overlap_rows.append(last['hash_bound_first_round_divergence'])
                if last['configuration'].get('qwen35_author_path_asymmetry') is not True:
                    controlled[row['id']]=last['matched_pair_ratio']
                    symmetric_agreement_rows.append((requests,first,exact,prefix))
        def agreement_stats(rows):
            req=sum(x[0] for x in rows); first=sum(x[1] for x in rows); exact=sum(x[2] for x in rows)
            return dict(accepted_points=len(rows),requests=req,first_matches=first,exact_matches=exact,
                        first_match_fraction=first/req if req else None,exact_match_fraction=exact/req if req else None,
                        request_weighted_mean_prefix=sum(x[0]*x[3] for x in rows)/req if req else None)
        unions.update(ratios)
        geomean=lambda vals: exp(sum(log(r) for r in vals.values())/len(vals)) if vals else None
        coverage[scope] = {'accepted_points':len(ratios), 'geomean_denominator':len(ratios),
                           'geomean_ratio':geomean(ratios),
                           'hash_bound_first_round_divergence':{'points_with_bound_evidence':len(overlap_rows),
                               'requests':sum(c['requests'] for c in overlap_rows),
                               'exact_sequence_matches':sum(c['exact_sequence_matches'] for c in overlap_rows),
                               'overlapping_token_divergences':sum(c['overlapping_token_divergences'] for c in overlap_rows),
                               'strict_prefix_only_differences':sum(c['strict_prefix_only_differences'] for c in overlap_rows),
                               'scope':'Only points with a hash-bound supplemental receipt. Strict prefixes do not identify a stop reason.'},
                           'excluding_author_path_asymmetry_denominator':len(controlled),
                           'excluding_author_path_asymmetry_geomean':geomean(controlled),
                           'first_round_agreement':agreement_stats(agreement_rows),
                           'first_round_agreement_excluding_author_path_asymmetry':agreement_stats(symmetric_agreement_rows),
                           'agreement_scope':'Request-weighted first-round comparison of one validated pair per point; not independent repeats, correctness accuracy or cross-stack aggregation.',
                           'point_ids':sorted(ratios)}
    return {'registered_points':len(ids), 'distinct_accepted_points':len(unions), **coverage}


def main():
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('upstream',type=Path);cli.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1]);args=cli.parse_args()
    registry=json.loads((args.repo/'experiments/experiment_registry.json').read_text());cpu=json.loads((args.repo/'results/cpu-03.json').read_text())
    assert registry['upstream_sha']==cpu['upstream_sha']==BASE
    retention=json.loads((args.repo/'results/l20-lfm2-retention-01.json').read_text())
    path9=args.repo/'results/l20-lfm2-fig9-legacy-01.json'
    fig9=json.loads(path9.read_text()) if path9.is_file() else {}
    path_cpu=args.repo/'results/cpu-regression-extended-01.json'
    cpu_extended=json.loads(path_cpu.read_text()) if path_cpu.is_file() else {}
    path_remaining=args.repo/'results/cpu-regression-remaining-01.json'
    cpu_remaining=json.loads(path_remaining.read_text()) if path_remaining.is_file() else {}
    assert retention['upstream_sha']==fig9.get('upstream_sha',BASE)==cpu_extended.get('upstream_sha',BASE)==cpu_remaining.get('upstream_sha',BASE)==BASE
    comparisons=[build(r,args.repo,args.upstream/'paper-repro/results',cpu,retention,fig9,cpu_extended,cpu_remaining) for r in registry['experiments']]
    print(json.dumps({'upstream_sha':BASE,'null_means':'No directly transcribed or matched value, never zero or an inferred result. Paper figure link remains the original reference.',
                      'figure6_coverage':figure6_coverage(comparisons),'comparisons':comparisons},ensure_ascii=False,indent=2,allow_nan=False))

if __name__=='__main__': main()
