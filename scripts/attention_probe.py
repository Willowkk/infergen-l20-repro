#!/usr/bin/env python3
"""Supplemental CUDA check: cached causal attention vs full-prefix recomputation.
Not a model benchmark or a replacement for any paper figure.
"""
import json
import statistics
import time

import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa


def main():
    assert torch.cuda.device_count()==1 and 'L20' in torch.cuda.get_device_name(0)
    torch.manual_seed(2026)
    dev='cuda:0'; dtype=torch.bfloat16; steps=24; heads=8; head_dim=64
    rows=[]
    for length in (512,2048,8192):
        q,k,v=[torch.randn(1,heads,length+steps,head_dim,device=dev,dtype=dtype) for _ in range(3)]
        def full():
            return torch.cat([sdpa(q[:,:,:i], k[:,:,:i], v[:,:,:i], is_causal=True)[:,:,-1:]
                              for i in range(length+1,length+steps+1)],dim=2)
        def inc():
            return torch.cat([sdpa(q[:,:,i-1:i],k[:,:,:i],v[:,:,:i],is_causal=False)
                              for i in range(length+1,length+steps+1)],dim=2)
        with torch.inference_mode():
            y=full(); z=inc(); torch.cuda.synchronize()
            error=float((y.float()-z.float()).abs().max().item()); assert error<0.02, error
            for f in (full,inc):
                f(); torch.cuda.synchronize()
            timings={f.__name__:[] for f in (full,inc)}
            for i in range(3):
                for f in ((full,inc) if i%2==0 else (inc,full)):
                    torch.cuda.synchronize(); t=time.perf_counter(); f(); torch.cuda.synchronize()
                    timings[f.__name__].append(time.perf_counter()-t)
            rows.append({'prompt_tokens':length,'round_seconds':timings,'max_abs_error':error,
                         'attention_only_ratio':statistics.median(timings['full'])/statistics.median(timings['inc']),
                         'logical_kv_bytes_at_last_step':2*heads*head_dim*(length+steps)*2})
    receipt={'source':'independent_measurement','kind':'supplemental_attention_operator_only','dtype':'BF16',
             'seed':2026,'heads':heads,'head_dim':head_dim,'steps':steps,'warmup_rounds':1,
             'device':torch.cuda.get_device_name(0),'torch':torch.__version__,'cuda':torch.version.cuda,
             'points':rows,'limits':'No model, inference engine, projections, storage I/O, or dataset. Both arms read pre-created Q/K/V views; only attention work is compared.'}
    print('INFERGEN_ATTENTION_RECEIPT='+json.dumps(receipt,allow_nan=False),flush=True)


if __name__=='__main__': main()
