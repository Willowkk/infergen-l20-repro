#!/usr/bin/env python3
"""Full-weight LFM2: compare CPU eager full-prefix and incremental logits on identical histories."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from statistics import median

from archive_fig6_pair import BASE, file_sha, need


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for x in ('upstream','snapshot','datasets','output'):
        p.add_argument(x,type=Path)
    p.add_argument('--research-author-numerics',action='store_true',help='Explicitly mirror the author Table 1 numerical override; this is a diagnostic, not certification.')
    a=p.parse_args()
    need(file_sha(a.snapshot/'model.safetensors')=='15ee648709c5d878c254882ae9539ea8c7b2ea8b863a686b60a7feb76a117b5b','unpinned checkpoint')
    data_sha=file_sha(a.datasets/'govreport.json')
    need(data_sha=='359778bc1ca8f1ef0374f86b7fd434e2ce77513be5788be84f0cc744fe9aaa70','unpinned workload')
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',INFERGEN_DATASETS_DIR=str(a.datasets.resolve()))
    up=a.upstream.resolve(); sys.path[:0]=[str(up),str(up/'paper-repro/scripts')]
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as transformers_version
    from infergen.planning import synthesize_forward
    from vllm_helper import load_govreport_fixed_len
    need(not torch.cuda.is_available(),'CPU-only diagnostic')
    torch.set_num_threads(8)
    model=AutoModelForCausalLM.from_pretrained(a.snapshot,dtype=torch.bfloat16,attn_implementation='eager',local_files_only=True).eval()
    tok=AutoTokenizer.from_pretrained(a.snapshot,local_files_only=True)
    class Trunk(torch.nn.Module):
        def __init__(self, inner):
            super().__init__(); self.inner=inner
        def forward(self, tokens):
            return self.inner.model(tokens.unsqueeze(0),use_cache=False).last_hidden_state.squeeze(0)
    plan=synthesize_forward(Trunk(model).eval(),torch.arange(16,dtype=torch.long),max_length=256,external_libraries=('transformers',))
    mode=plan.describe().get('mode'); need(mode=='derived','expected actual Derived plan')
    head=model.get_output_embeddings(); groups=[]
    with torch.no_grad():
        for length in (32,128):
            prompts=load_govreport_fixed_len(tok,prompt_len=length,num_prompts=2)
            measures=[]
            for idx,ids in enumerate(prompts):
                cur=torch.tensor(ids,dtype=torch.long); plan.reset(); h=plan.append(cur,allow_unverified_numerics=a.research_author_numerics)
                for step in range(8):
                    left=model(input_ids=cur.unsqueeze(0),use_cache=False,logits_to_keep=1).logits[0,-1].float()
                    right=head(h[-1:])[0].float()
                    need(bool(torch.isfinite(left).all() and torch.isfinite(right).all()),'nonfinite logits')
                    best,second=left.topk(2).values.tolist()
                    x=left.argmax(); y=right.argmax(); same=bool(x==y)
                    delta=(left-right).abs()
                    measures.append({'prompt_index':idx,'step':step,'argmax_equal':same,
                                     'eager_top2_margin':best-second,'max_abs_logit_error':float(delta.max()),
                                     'mean_abs_logit_error':float(delta.mean()),
                                     'relative_l2_logit_error':float(torch.linalg.vector_norm(left-right)/torch.linalg.vector_norm(left))})
                    if step<7:
                        nxt=x.reshape(1)
                        cur=torch.cat([cur,nxt]); h=plan.append(nxt,allow_unverified_numerics=a.research_author_numerics)
            groups.append({'input_tokens':length,'requests':2,'steps_per_request':8,'input_sha256':hashlib.sha256(json.dumps(prompts,separators=(',',':')).encode()).hexdigest(),
                           'argmax_equal_steps':sum(x['argmax_equal'] for x in measures),
                           'median_eager_top2_margin':median(x['eager_top2_margin'] for x in measures),'steps':measures})
    receipt={'schema_version':1,'source':'independent_cpu_model_diagnostic','run_id':'cpu-lfm2-teacher-forced-01','upstream_sha':BASE,
             'model':'LFM2-2.6B','revision':'36ed799f7024ef169ba92ffe184821835e15cc66','data_sha256':data_sha,
             'threads':8,'dtype':'BF16','torch':torch.__version__,'transformers':transformers_version,'mode':mode,
             'allow_unverified_numerics':a.research_author_numerics,
             'scope':'Full real weights; CPU, both use eager attention. Teacher forced on the eager argmax, not timing or a vLLM result; no full-sequence or GPU equivalence inference.',
             'groups':groups}
    with a.output.open('x') as f:
        json.dump(receipt,f,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__':
    main()
