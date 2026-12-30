#!/usr/bin/env python3
"""Replay Figure 9 token traces through the real Rust host scheduler, without tensor execution."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from fig9_prefix_availability import BASE, DATA, sha


def replay(prompts, blocks, requires_snapshot, snapshots, slots=16, decode_tokens=128):
    import torch
    from infergen.runtime._native_rt import RustHostScheduler
    sched=RustHostScheduler(slots,4096,True,blocks,16)
    slab=torch.zeros(sched.layout_info()['total_bytes']//8,dtype=torch.int64)
    sched.bind_slab(slab,1,None,False)
    sched.enable_prefix_cache(16,requires_snapshot,snapshots)
    sched.reset_session([len(p) for p in prompts],decode_tokens,[],[],slots)
    sched.set_session_tokens(prompts)
    admissions=peak=steps=preemptions=0
    def admit():
        nonlocal admissions,peak
        while (batch := sched.admit_batch_with_prefix(512)):
            admissions+=len(batch)
            for idx,slot,length,retry,matched,previous,points in batch:
                if previous is not None:
                    sched.unpin_snapshot(previous)
                for end in points:
                    sid=sched.acquire_snapshot_for_write(slot) if requires_snapshot else None
                    if not requires_snapshot or sid is not None:
                        sched.seal_prefix_savepoint(slot,end,sid)
            sched.on_prefill_tokens([a[0] for a in batch],[a[1] for a in batch],[1]*len(batch))
            peak=max(peak,sched.n_active)
    admit()
    while sched.n_active:
        _,preempt,*_=sched.prepare_decode_chunk(slots,False,False)
        if preempt:
            sched.preempt_one(); preemptions+=1
            if preemptions > 4*len(prompts):raise RuntimeError('preemption did not converge')
            continue
        freed=sched.consume_single_step_tokens([1]*sched.n_active); steps+=1
        if freed and sched.has_pending or not sched.n_active and sched.has_pending:
            admit()
    results=sched.results()
    assert len(results)==len(prompts) and all(len(x)==decode_tokens for x in results)
    assert not sched.has_pending
    s=dict(sched.prefix_cache_stats())
    return dict(active_slots=slots,allocated_kv_blocks=blocks,requires_snapshot=requires_snapshot,
                snapshot_slots=snapshots,admissions=admissions,peak_active_requests=peak,
                decode_scheduler_steps=steps,preemptions=preemptions,
                verified_output_token_count=sum(map(len,results)),cache_counters=s)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('upstream',type=Path);p.add_argument('tokenizer',type=Path);p.add_argument('datasets',type=Path)
    p.add_argument('--tokenizer-sha',required=True);p.add_argument('--blocks',type=int,required=True)
    a=p.parse_args()
    git=['git','-C',str(a.upstream)]; assert subprocess.check_output(git+['rev-parse','HEAD'],text=True).strip()==BASE
    assert not subprocess.check_output(git+['status','--porcelain','--untracked-files=no'])
    assert sha(a.tokenizer/'tokenizer.json')==a.tokenizer_sha and all(sha(a.datasets/n)==h for n,h in DATA.items())
    os.environ.update(INFERGEN_DATASETS_DIR=str(a.datasets.resolve()),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    sys.path.insert(0,str(a.upstream/'paper-repro'/'scripts'))
    from bench_fig9_cow import build_workloads
    import transformers
    tok=transformers.AutoTokenizer.from_pretrained(a.tokenizer)
    workloads=build_workloads(tok)
    configs={'paged_only':(False,0),'snapshot_32':(True,32),'snapshot_128':(True,128)}
    print(json.dumps(dict(source='independent_cpu_rust_scheduler_replay',upstream_sha=BASE,
          transformers=transformers.__version__,model='LFM2-2.6B',tokenizer_sha256=a.tokenizer_sha,
          workload_sha256=DATA,block_tokens=16,
          scope='Real tokenizer and real Rust host scheduler. Constant substitute decode tokens and placeholder metadata-only snapshots; no model forward, CUDA, storage I/O or performance conclusion.',
          workloads={w:{k:replay(seq,a.blocks,*v) for k,v in configs.items()} for w,seq in workloads.items()}),indent=2))


if __name__=='__main__':main()
