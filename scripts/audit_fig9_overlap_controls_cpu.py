#!/usr/bin/env python3
"""Run three shape-matched prefix controls on full LFM2 with real CPU Rust scheduling."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from subprocess import check_output
import sys

from fig9_phase_meter import measure_phases
from fig9_prefix_availability import BASE, DATA, sha, available
from verify_snapshot import verify


def controls(ids):
    chosen = []
    first = set()
    for i in range(0, len(ids) - 63, 64):
        p = ids[i:i+64]
        if p[0] not in first:
            chosen.append(p)
            first.add(p[0])
        if len(chosen) == 4:
            break
    if len(chosen) != 4:
        raise ValueError('four fixed-length, distinct-start spans required')
    a, b, c, d = chosen
    if a[32] == c[32] or b[32] == d[32]:
        raise ValueError('the fixed inputs do not diverge at exactly 32 tokens')
    return {'zero_overlap': [a,b,c,d], 'half_overlap': [a,b,a[:32]+c[32:],b[:32]+d[32:]],
            'exact_duplicates': [a,b,a,b]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('upstream','snapshot','manifest','datasets','output'):
        p.add_argument(key,type=Path)
    p.add_argument('--context', type=int, choices=(96, 512), default=512)
    a=p.parse_args()
    up=a.upstream.resolve(strict=True)
    git=['git','-C',str(up)]
    if a.output.exists() or up in a.output.resolve().parents or check_output(git+['rev-parse','HEAD'],text=True).strip()!=BASE or check_output(git+['status','--porcelain','--untracked-files=no']):
        p.error('requires fixed author source and a new receipt outside that tree')
    snap=verify(a.manifest,a.snapshot)
    if (snap['model'],snap['revision'])!=('LiquidAI/LFM2-2.6B','36ed799f7024ef169ba92ffe184821835e15cc66') or any(sha(a.datasets/k)!=v for k,v in DATA.items()):
        p.error('wrong snapshot or dataset')
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    sys.path.insert(0,str(up))
    import torch
    import transformers
    from infergen.planning import synthesize_forward
    from infergen.runtime.batch import NativeBatchEngine
    if sys.platform!='linux' or torch.__version__!='2.14.0+cpu' or transformers.__version__!='5.22.2':
        p.error('requires the designated CPU stack')
    torch.set_num_threads(8)
    tok=transformers.AutoTokenizer.from_pretrained(a.snapshot,local_files_only=True)
    ids=tok.encode(json.loads((a.datasets/'govreport.json').read_bytes())[0],add_special_tokens=False)
    prompts=controls(ids)
    model=transformers.AutoModelForCausalLM.from_pretrained(a.snapshot,dtype=torch.bfloat16,
                attn_implementation='eager',local_files_only=True).eval()

    class Trunk(torch.nn.Module):
        def __init__(self,m):
            super().__init__()
            self.model=m.model

        def forward(self,tokens):
            return self.model(tokens.unsqueeze(0),use_cache=False).last_hidden_state.squeeze(0)

    with torch.no_grad():
        plan=synthesize_forward(Trunk(model).eval(),torch.arange(16,dtype=torch.long),max_length=a.context,
                                external_libraries=('transformers',))
    observations={}
    for name, group in prompts.items():
        arms={}; outputs={}
        for enable in (False,True):
            side='auto_cow' if enable else 'no_cache'
            opts={'prefix_snapshot_stride':16,'prefix_snapshot_slots':32} if enable else {}
            engine=NativeBatchEngine(plan.clone(),model.get_output_embeddings(),max_batch_size=1,max_seq_len=a.context,
                    use_cudagraph=False,kv_layout='paged',block_size=16,scheduler='rust',enable_prefix_cache=enable,**opts)
            if engine.scheduler_backend!='rust' or engine.prefix_cache_enabled!=enable:
                raise RuntimeError('unexpected scheduler or cache mode')
            with measure_phases(engine) as phases:
                outputs[side]=engine.generate(group,max_new_tokens=4,allow_unverified_numerics=True)
            if len(outputs[side])!=4 or any(len(out)!=4 for out in outputs[side]):
                raise RuntimeError('incomplete model execution')
            for v in phases['phase_samples'].values():
                v.pop('host_ms')
            arms[side]={'phase_counts':phases,'cache_stats':engine.prefix_cache_stats() if enable else None,
                        'allocated_kv_blocks':next(pool.shape[0] for mode,pool in zip(engine._kv_modes,engine._kv_pools) if mode=='paged')}
            del engine
        opportunity=available(group,16)
        got=arms['auto_cow']['phase_counts']['restored_tokens']
        if (name=='zero_overlap' and got!=0) or got>opportunity['block_eligible_tokens'] or arms['no_cache']['phase_counts']['restored_tokens']!=0:
            raise RuntimeError('prefix counts violate the negative control or lexical bounds')
        observations[name]={'input_token_sha256':hashlib.sha256(json.dumps(group,separators=(',',':')).encode()).hexdigest(),
                    'analytical_opportunity':opportunity,'arms':arms,
                    'complete_output_matches':sum(a==b for a,b in zip(outputs['no_cache'],outputs['auto_cow']))}
        print(name,got,observations[name]['complete_output_matches'],arms['auto_cow']['cache_stats']['evictions_blocks'],flush=True)
    result={'schema_version':1,'source':'independent_cpu_model_diagnostic','run_id':f'cpu-fig9-lfm2-overlap-controls-context{a.context}-02',
            'upstream_sha':BASE,'model':snap['model'],'revision':snap['revision'],'manifest_sha256':sha(a.manifest),
            'datasets_sha256':DATA,'script_sha256':sha(Path(__file__)),'torch':torch.__version__,'transformers':transformers.__version__,
            'dtype':'BF16','threads':8,'block_size':16,'snapshot_stride':16,'snapshot_slots':32,'slot_count':1,
            'context_capacity_tokens':a.context,'requests_per_control':4,'input_tokens_per_request':64,'output_tokens_per_request':4,'allow_unverified_numerics':True,
            'controls':observations,'scope':'Full weights, fixed GovReport-derived spans and real Rust host scheduling on CPU. Exact duplicates are an input control, not an implementation of exact-only caching. This is not L20 timing or device I/O.'}
    with a.output.open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
