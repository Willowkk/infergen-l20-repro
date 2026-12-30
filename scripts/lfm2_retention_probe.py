#!/usr/bin/env python3
"""Compare the LFM2 retained plan, actual state storage and allocator on three lengths."""
import argparse
import dataclasses
import functools
import hashlib
import json
from pathlib import Path
import sys


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('upstream','weights','dataset'): cli.add_argument(k,type=Path)
    cli.add_argument('--target', action='store_true', help='Require and label the author CUDA 13 software stack')
    a=cli.parse_args()
    if a.target:
        assert sha(a.dataset/'govreport.json')=='359778bc1ca8f1ef0374f86b7fd434e2ce77513be5788be84f0cc744fe9aaa70'
    assert sha(a.weights/'model.safetensors')=='15ee648709c5d878c254882ae9539ea8c7b2ea8b863a686b60a7feb76a117b5b'
    sys.path[:0]=[str(a.upstream.resolve()),str(a.upstream.resolve()/'paper-repro/scripts')]
    import os
    os.environ['INFERGEN_DATASETS_DIR']=str(a.dataset.resolve())
    if sys.version_info < (3,12):
        old=dataclasses.make_dataclass
        @functools.wraps(old)
        def factory(*args,module=None,**kwargs):
            t=old(*args,**kwargs)
            if module is not None: t.__module__=module
            return t
        dataclasses.make_dataclass=factory
    import torch
    import transformers as hf
    from vllm_helper import load_govreport_fixed_len
    from infergen.planning import synthesize_forward

    assert torch.cuda.device_count()==1 and 'L20' in torch.cuda.get_device_name()
    if a.target:
        assert sys.version_info[:2]==(3,12) and (torch.__version__,torch.version.cuda,hf.__version__)==('2.14.0+cu130','13.0','5.22.2')
    tok=hf.AutoTokenizer.from_pretrained(a.weights,local_files_only=True)
    model=hf.AutoModelForCausalLM.from_pretrained(a.weights,local_files_only=True,dtype=torch.bfloat16,attn_implementation='eager').cuda().eval()
    class Trunk(torch.nn.Module):
        def __init__(self, full):
            super().__init__(); self.full=full
        def forward(self, ids):
            return self.full.model(ids.unsqueeze(0),use_cache=False).last_hidden_state.squeeze(0)

    x=torch.arange(16,device='cuda')%model.config.vocab_size
    prog=synthesize_forward(Trunk(model).eval(),x,max_length=8384,external_libraries=('transformers',))
    mode=prog.describe().get('mode')
    assert mode=='derived',mode
    rows=[]
    with torch.no_grad():
        for length in (512,2048,8192):
            ids,=load_govreport_fixed_len(tok,prompt_len=length,num_prompts=1)
            assert len(ids)==length
            prog.reset(); torch.cuda.synchronize(); torch.cuda.empty_cache()
            initial=torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
            h=prog.append(torch.tensor(ids,device='cuda'),allow_unverified_numerics=True)
            torch.cuda.synchronize(); assert h.shape[0]==length
            del h
            plan=prog.retention(committed=length)['items']
            tensors=list(prog.retained_tensors())
            storages={}; shapes={}
            for t in tensors:
                if not t.is_cuda or not t.numel(): continue
                s=t.untyped_storage(); storages[s.data_ptr()]=s.nbytes()
                key=(tuple(t.shape),str(t.dtype),t.element_size())
                shapes[key]=shapes.get(key,0)+1
            bounded=sum(i.get('retained_bytes',0) for i in plan if i.get('bounded'))
            growing=sum(i.get('retained_bytes',0) for i in plan if not i.get('bounded'))
            # LFM2's observed bounded entries are rolling rows. Replace each physical
            # span by the entire context; do not multiply the whole window by T.
            full=0; rings=[]
            for item in plan:
                if item.get('kind')!='row_ring': continue
                n=int(item['retention'].split(' ',1)[0]); b=item['retained_bytes']; assert n>0 and b % n==0
                rings.append({'span':n,'retained_bytes':b,'row_bytes':b//n}); full+=b//n*length
            assert rings and sum(r['retained_bytes'] for r in rings)==bounded
            row=dict(input_tokens=length, bounded_state_bytes=bounded, growing_state_bytes=growing,
                     estimated_full_history_bytes=growing+full,row_rings=rings,tensor_shapes=[{'shape':shape,'dtype':d,'item_bytes':e,'count':n} for (shape,d,e),n in sorted(shapes.items())],
                     retained_unique_storage_bytes=sum(storages.values()),allocator_before_bytes=initial,
                     allocator_after_bytes=torch.cuda.memory_allocated(), allocator_peak_bytes=torch.cuda.max_memory_allocated())
            rows.append(row)
            print('INFERGEN_STATE_ROW='+json.dumps(row,allow_nan=False),flush=True)
    print('INFERGEN_STATE_RECEIPT='+json.dumps(dict(source='independent_measurement',kind='target_fig10c_measurement' if a.target else 'compatibility_fig10c_measurement',gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,transformers=hf.__version__,mode=mode,rows=rows,limits='Logical state and unique allocation are distinct; full history is a counterfactual estimate, not actual storage I/O.'),allow_nan=False),flush=True)


if __name__=='__main__': main()
