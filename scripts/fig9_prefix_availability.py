#!/usr/bin/env python3
"""Analyze Figure 9 prefix availability before scheduler and GPU effects."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

BASE='e2a69855bb0de3663abef45b182dbc20e01dac01'
DATA={'sharegpt.json':'1a5074614b4ca53ab88a32ee26fe851de59e02ff1ad699b3d24a22057487bf76',
      'govreport.json':'359778bc1ca8f1ef0374f86b7fd434e2ce77513be5788be84f0cc744fe9aaa70'}


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def available(prompts, block):
    # Each earlier complete prompt is assumed visible, with no eviction or admission overlap.
    # The strict bound leaves at least one token to evaluate, as in Rust PrefixPool.peek_prefix.
    seen=set(); exact=0; all_matched=0; hit=0; cached=0
    for prompt in prompts:
        seq=tuple(prompt)
        exact += seq in seen
        best=0
        for prev in seen:
            match=next((i for i,(u,v) in enumerate(zip(seq,prev)) if u!=v),min(len(seq),len(prev)))
            best=max(best,match)
        all_matched+=int(best>0)
        bound=min(best,max(0,len(seq)-1))//block*block
        hit+=int(bound>0); cached+=bound
        seen.add(seq)
    return dict(requests=len(prompts),input_tokens=sum(map(len,prompts)),exact_prior_matches=exact,
                lexical_nonempty_prefix_matches=all_matched,block_eligible_prior_matches=hit,block_eligible_tokens=cached)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('upstream',type=Path);p.add_argument('tokenizer',type=Path);p.add_argument('datasets',type=Path)
    p.add_argument('--tokenizer-sha',required=True);p.add_argument('--label',choices=('Qwen3-8B','LFM2-2.6B'),required=True)
    a=p.parse_args(); git=['git','-C',str(a.upstream)]
    assert subprocess.check_output(git+['rev-parse','HEAD'],text=True).strip()==BASE
    assert not subprocess.check_output(git+['status','--porcelain','--untracked-files=no'])
    assert sha(a.tokenizer/'tokenizer.json')==a.tokenizer_sha
    assert all(sha(a.datasets/name)==digest for name,digest in DATA.items())
    os.environ.update(INFERGEN_DATASETS_DIR=str(a.datasets.resolve()),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    sys.path.insert(0,str(a.upstream/'paper-repro'/'scripts'))
    import transformers
    from bench_fig9_cow import build_workloads
    tok=transformers.AutoTokenizer.from_pretrained(a.tokenizer)
    workloads=build_workloads(tok)
    receipt=dict(source='independent_cpu_tokenizer_trace',upstream_sha=BASE,model=a.label,
                 transformers=transformers.__version__,tokenizer_sha256=a.tokenizer_sha,workload_sha256=DATA,
                 page_tokens=16,scope='Tokenized prompts are real. Prior-visible and no-eviction counts are analytical, not scheduler or device measurements.',
                 workloads={name:available(prompts,16) for name,prompts in workloads.items()})
    print(json.dumps(receipt,indent=2))


if __name__=='__main__': main()
