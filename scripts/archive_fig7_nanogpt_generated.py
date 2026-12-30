#!/usr/bin/env python3
"""Archive two measured NanoGPT generated arms; not a four-arm or parity result."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from statistics import median

from archive_fig6_pair import BASE, WORKLOADS, need

ARM_RE = {
    'infergen_native': re.compile(r'^\[fig7\]\[(NanoGPT(?:41|85))\]\[infergen_native\]\[(\w+)\] r([123]): (\d+) tok / ([0-9.]+)s = ([0-9.]+) tok/s$'),
    'infergen_vllm': re.compile(r'^\[infergen_vllm\]\[(NanoGPT(?:41|85))\]\[(\w+)\] round ([123])/3: (\d+) tok / ([0-9.]+)s = ([0-9.]+) tok/s$'),
}
TAG = 'INFERGEN_FIG7_TARGET_RECEIPT='
PARAMS = {'NanoGPT41': 268665620, 'NanoGPT85': 346134413}
EXPECTED = {'upstream.tar.gz', 'inputs.tar.gz', 'fig7-nanogpt-align-input-vocab.patch',
            'tokenizer/tokenizer.json', 'datasets/sharegpt.json', 'datasets/humaneval.json', 'datasets/govreport.json'}


def capture(stdout, terminal, meta):
    """Terminal records must be independently bound to the same Run/Trial/Pod."""
    model = meta['model']
    need(model in PARAMS and meta['pod_exit_code'] == 0 and meta['platform_state'] in ('done','success')
         and meta['same_worker_verified'] is True and re.fullmatch(r'l20-fig7-nanogpt(?:41|85)-cu130-\d+', meta['run_id']), 'target worker not verified')
    lines = stdout.decode(errors='replace').splitlines()
    def relevant(x):
        return x.startswith((TAG,'INFERGEN_JOB_EXIT=','INFERGEN_FIG7_MODULO_INPUT ','[fig7]','[infergen_vllm]'))
    need(sorted(filter(relevant,lines)) == sorted(filter(relevant,terminal)), 'terminal measurements differ from stdout')
    need(lines.count('INFERGEN_JOB_EXIT=0') == 1 and all(f'{p}: OK' in lines for p in EXPECTED), 'missing wrapper or input validation')
    need({x for x in lines if x.startswith('INFERGEN_FIG7_MODULO_INPUT ')} ==
         {f'INFERGEN_FIG7_MODULO_INPUT {w} vocab=50304' for w in WORKLOADS}, 'vocabulary alignment not observed for all workloads')
    marks = [(i,json.loads(x[len(TAG):])) for i,x in enumerate(lines) if x.startswith(TAG)]
    need(len(marks)==1,'missing final business result')
    mark, receipt = marks[0]
    need(receipt['model']==model and receipt['params_M']==round(PARAMS[model]/1e6,2)
         and set(receipt['systems'])==set(ARM_RE) and mark<lines.index('INFERGEN_JOB_EXIT=0'), 'wrong model or benchmark arms')
    rows = {w: {} for w in WORKLOADS}
    positions = {}
    for arm, pattern in ARM_RE.items():
        obs = {}
        positions[arm] = []
        for i,x in enumerate(lines):
            if m:=pattern.fullmatch(x):
                name,w,j,t,s,r=m.groups(); j,t,s,r=int(j),int(t),float(s),float(r)
                need(name==model and w in WORKLOADS and (w,j) not in obs and i<mark, 'duplicate / mismatched timed round')
                n,cap=WORKLOADS[w]; margin=.005001 if arm=='infergen_native' else .000501
                need(n <= t <= n*cap and s>margin and t/(s+margin)-.0051<=r<=t/(s-margin)+.0051, 'out of protocol timing')
                obs[w,j]=dict(round=j,output_tokens=t,wall_s_log=s,tok_s=r)
                positions[arm].append(i)
        need(len(obs)==9,'missing timed round')
        for w,(n,cap) in WORKLOADS.items():
            timed=[obs[w,j] for j in (1,2,3)]; a=receipt['systems'][arm][w]; values=[z['tok_s'] for z in timed]
            need(a['round_tok_s']==values and a['median_tok_s']==median(values),'round receipt mismatch')
            if arm=='infergen_vllm':
                need((a['num_prompts'],a['max_out'])==(n,cap) and a['round_out_tokens']==[z['output_tokens'] for z in timed],
                     'unexpected generated vLLM output accounting')
                for s,z in zip(a['round_wall_s'],timed,strict=True):
                    need(abs(s-z['wall_s_log'])<=.00051, 'wall times disagree')
                    z['wall_s_receipt']=s
            rows[w][arm]=dict(requests=n,output_cap=cap,rounds=timed,median_tok_s=median(values))
    need(max(positions['infergen_native'])<min(positions['infergen_vllm']), 'the arms overlapped')
    return dict(source='independent_measurement', environment='target', upstream_sha=BASE, run_id=meta['run_id'], model=model,
                parameter_count=PARAMS[model], gpu='NVIDIA L20', pod_exit_code=0, platform_state=meta['platform_state'],
                started_utc=meta['started_utc'], finished_utc=meta['finished_utc'], stdout_sha256=hashlib.sha256(stdout).hexdigest(),
                scope='two generated arms, vocabulary-aligned diagnostic', weights='author public transcription and seed 42 random weights',
                matched_pair_ratio=None, matched_four_arm_comparison=None, sequence_agreement=None,
                limitations='Native performs the author's short HumanEval warmup, not a full workload-shaped warmup; first-round timing can include additional compilation or startup in either arm. Exact GPU prompt digest/sequence parity not observed; CPU tokenizer audit is separate. Do not compare missing recompute or handwritten arms, or infer a controlled speedup.',
                workloads=rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('stdout','terminal_archive','validated_metadata','output'):
        p.add_argument(arg,type=Path)
    a=p.parse_args(); archive=json.loads(a.terminal_archive.read_text()); m=json.loads(a.validated_metadata.read_text())
    need(not archive['truncated'] and str(archive['trial'])==str(m['trial']) and str(archive['pod'])==str(m['pod']), 'terminal origin mismatch')
    tls=[v['content'] for page in archive['pages'] for v in page.get('data',[])]
    out=capture(a.stdout.read_bytes(),tls,m)
    with a.output.open('x') as f:
        json.dump(out,f,indent=2,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
