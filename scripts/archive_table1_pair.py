#!/usr/bin/env python3
"""Validate a recovered Table 1 marker; publish aggregate measurements only."""
import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median

BASE = 'e2a69855bb0de3663abef45b182dbc20e01dac01'
GOVREPORT = '359778bc1ca8f1ef0374f86b7fd434e2ce77513be5788be84f0cc744fe9aaa70'
ARMS = ('recompute_torch_compile', 'infergen_incremental_native')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def extract(raw, run_id, pod_exit, model, length, project_sha, runner_sha):
    require(pod_exit == 0, 'independently verified pod exit 0 is required')
    require(re.fullmatch(r'l20-[a-z0-9-]+', run_id), 'invalid public run id')
    require(re.fullmatch(r'[a-f0-9]{40}', project_sha) and re.fullmatch(r'[a-f0-9]{64}', runner_sha), 'invalid provenance')
    lines = raw.decode(errors='replace').splitlines()
    require(lines.count('INFERGEN_JOB_EXIT=0') == 1, 'expected one clean business exit')
    driver = [json.loads(v.split('=',1)[1]) for v in lines if v.startswith('INFERGEN_CUDA_DRIVER_API=')]
    require(len(driver) == 1 and driver[0]['result'] == 0 and driver[0]['driver_api'] >= 13000, 'CUDA driver gate missing')
    markers = [json.loads(v.split('=',1)[1]) for v in lines if v.startswith('INFERGEN_TABLE1_RECEIPT=')]
    require(len(markers) == 1, 'expected one Table 1 receipt from the same worker')
    x, = markers
    require((x['source'], x['upstream_sha'], x['kind'], x['model'], x['gpu'], x['status']) ==
            ('independent_measurement', BASE, 'target_stack_table1_protocol', model, 'NVIDIA L20', 'Completed'), 'wrong experiment identity')
    require(x['inputs'] == dict(requests=8, prompt_tokens=length, output_tokens=128, batch=1, dtype='BF16'), 'wrong protocol')
    require(x['torch']=='2.14.0+cu130' and x['cuda']=='13.0' and x['transformers']=='5.22.2' and
            re.fullmatch(r'3\.12\.\d+',x['python']), 'wrong target version')
    require(x['govreport_sha256']==GOVREPORT and re.fullmatch(r'[a-f0-9]{40}', x['revision']) and
            re.fullmatch(r'[a-f0-9]{64}',x['checkpoint_manifest_sha256']), 'checkpoint or data provenance missing')
    require(x['rounds'] == dict.fromkeys(ARMS,3) and x['round_counts']==x['rounds'], 'wrong round counts')
    key=str(length)
    data={}
    for arm in ARMS:
        r=x['reference_result'][arm][key]; times=r['round_latency_s']; med=r['median_latency_s']
        require(len(times)==3 and all(math.isfinite(y) and y>0 for y in times) and median(times)==med, 'invalid latency rounds')
        require(math.isclose(r['throughput_tok_s'],1024/med,abs_tol=.0051), 'throughput does not match fixed token count')
        data[arm]={key:{k:r[k] for k in ('round_latency_s','median_latency_s','throughput_tok_s')}}
    ratio=data[ARMS[0]][key]['median_latency_s']/data[ARMS[1]][key]['median_latency_s']
    require(math.isclose(ratio,x['paired_ratio'],rel_tol=1e-12), 'wrong speedup')
    require(datetime.fromisoformat(x['started_at'])<datetime.fromisoformat(x['finished_at']), 'incorrect timestamps')
    for k in ('peak_allocator_allocated_bytes','peak_allocator_reserved_bytes'):
        require(type(x[k]) is int and x[k]>0, 'invalid memory counter')
    keep=('source','schema_version','upstream_sha','kind','model','revision','gpu','torch','cuda','python','transformers',
          'inputs','rounds','status','checkpoint_manifest_sha256','govreport_sha256','started_at','finished_at',
          'peak_allocator_allocated_bytes','peak_allocator_reserved_bytes')
    disabled = x.get('upstream_early_stop_disabled',False)
    require(type(disabled) is bool, 'invalid early-stop disclosure')
    order = x.get('arm_order',list(ARMS))
    require(order in (list(ARMS),list(reversed(ARMS))), 'invalid arm order')
    if 'arm_order' in x:
        markers = [s for s in lines if s.startswith(('[recompute]','[infergen-inc]'))]
        arm_tags = dict(zip(ARMS, ('[recompute]','[infergen-inc]')))
        require(len(markers)==6 and all(s.startswith(arm_tags[arm]) for s,arm in zip(markers,[order[0]]*3+[order[1]]*3)),
                'timed log order differs from receipt')
    return dict({k:x[k] for k in keep}, run_id=run_id,pod_exit_code=0,project_sha=project_sha,runner_sha256=runner_sha,
                reference_result=data,paired_ratio=ratio,upstream_early_stop_disabled=disabled,arm_order=order,
                driver_user_mode_compatibility={'driver_api':driver[0]['driver_api'],'host_driver_changed':False},
                private_stdout_sha256=hashlib.sha256(raw).hexdigest(),token_equivalence_measured=False,
                memory_scope='Maximum PyTorch allocator use over both arms; not per-arm or NVML peak.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('log',type=Path); p.add_argument('output',type=Path)
    p.add_argument('--run-id',required=True); p.add_argument('--pod-exit',required=True,type=int)
    p.add_argument('--model',required=True,choices=('Qwen3-8B','LFM2-2.6B'))
    p.add_argument('--length',required=True,type=int,choices=(512,2048,8192))
    p.add_argument('--project-sha',required=True); p.add_argument('--runner-sha256',required=True)
    a=p.parse_args()
    result=extract(a.log.read_bytes(),a.run_id,a.pod_exit,a.model,a.length,a.project_sha,a.runner_sha256)
    with a.output.open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
