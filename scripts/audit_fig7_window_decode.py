#!/usr/bin/env python3
"""Multi-step CPU diagnostic of the author NanoGPT handwritten KV window patch."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile

BASE='e2a69855bb0de3663abef45b182dbc20e01dac01'
PIN={'bench_fig7_unsupported.py':'32ffb5e0eeb20ca9ede75dd98da0f993f1013c3af4f70d0ee7b1685ac81fb373',
     'nanogpt_models.py':'8a49dd98a9406d60393f80da0619edfa53cbe7bd90e0ada13d6a87bf3138408b'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(a,b):
    if len(a)!=8 or len(b)!=8:
        raise ValueError('expected two eight-token outputs')
    first_bad=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),None)
    return dict(first_equal=a[0]==b[0],complete_equal=a==b,common_prefix_tokens=8 if first_bad is None else first_bad)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('upstream','patch','output'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    up=a.upstream.resolve(strict=True); scripts=up/'paper-repro/scripts'
    if a.output.exists() or any(sha(scripts/k)!=expected for k,expected in PIN.items()):
        p.error('fixed author files and a new output are required')
    sys.path[:0]=[str(scripts),str(up)]
    import torch
    from nanogpt_models import NanoGPT41,NanoGPT85
    from bench_fig7_unsupported import build_handwritten_nanogpt_decoder as original
    if sys.platform!='linux' or torch.version.cuda is not None or torch.__version__!='2.14.0+cpu':
        p.error('requires the designated Linux CPU environment')
    torch.set_num_threads(4)
    rng=torch.Generator().manual_seed(1157)
    prompts=[torch.randint(0,50304,(n,),generator=rng).tolist() for n in (127,128,129,256,1025)]
    rows=[]
    with tempfile.TemporaryDirectory(prefix='nanogpt-fp32-decode-') as d:
        root=Path(d); fn=root/'paper-repro/scripts/bench_fig7_unsupported.py';fn.parent.mkdir(parents=True)
        shutil.copyfile(scripts/fn.name,fn)
        subprocess.run(['patch','-p1','-i',str(a.patch.resolve(strict=True))],cwd=root,check=True,stdout=sys.stderr)
        patched=runpy.run_path(str(fn))['build_handwritten_nanogpt_decoder']
        for cls in (NanoGPT41,NanoGPT85):
            torch.manual_seed(42); model=cls(dynamic_rope=True).eval()
            baseline=original(model,cls.__name__); fixed=patched(model,cls.__name__)
            with torch.inference_mode():
                # No timing: each arm uses the exact same initial tokens and eight requests to extend.
                for ids in prompts:
                    ref=[]
                    for _ in range(8):
                        ref.append(int(model(torch.tensor(ids+ref,dtype=torch.long))[-1].argmax()))
                    old=baseline.generate_one(ids,8,None); new=fixed.generate_one(ids,8,None)
                    rows.append(dict(model=cls.__name__,parameters=sum(v.numel() for v in model.parameters()),input_tokens=len(ids),
                                     original=summarize(ref,old),patched=summarize(ref,new)))
            del baseline,fixed,model
    result=dict(schema_version=1,source='independent_cpu_model_diagnostic',run_id='cpu-fig7-nanogpt-window-decode-01',
                upstream_sha=BASE,source_hashes=PIN,patch_sha256=sha(a.patch),dtype='FP32',threads=4,
                versions={'torch':torch.__version__,'python':sys.version.split()[0]},model_seed=42,synthetic_seed=1157,
                generated_tokens=8,scope='Fixed random-weight transcriptions on CPU. Free-running greedy against eager full-prefix; synthetic tokens; no GPU, throughput or model-accuracy conclusion.',rows=rows)
    with a.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__':main()
