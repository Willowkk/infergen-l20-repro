#!/usr/bin/env python3
"""Verify actual GPU work. For TP>1, invoke with torchrun and one process per GPU."""
import argparse
import importlib
import json
import os
import subprocess
from datetime import timedelta


def triton_check(torch, rank):
    import triton
    import triton.language as tl

    @triton.jit
    def add_one(src, dst, block: tl.constexpr):
        ix = tl.arange(0, block)
        tl.store(dst + ix, tl.load(src + ix) + 1)

    x = torch.arange(256, device=f'cuda:{rank}', dtype=torch.int32)
    y = torch.empty_like(x)
    add_one[(1,)](x, y, 256)
    torch.cuda.synchronize()
    assert torch.equal(y, x + 1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpus', type=int, required=True)
    p.add_argument('--expect', default='L20')
    p.add_argument('--extensions', action='store_true', help='Require a real Triton kernel and a vLLM native extension')
    p.add_argument('--collective-mib', type=int, choices=(1, 8, 32, 64),
                   help='Supplement the scalar check with three BF16 all-reduces per rank')
    p.add_argument('--target-stack', action='store_true', help='Check paper core versions and CUDA build API')
    p.add_argument('--model', help='Local weight snapshot; single-GPU native vLLM one-token inference')
    a = p.parse_args()
    import torch
    if a.target_stack:
        import sys
        import transformers
        import vllm
        assert sys.version_info[:2] == (3, 12)
        assert torch.__version__.split('+')[0] == '2.14.0' and torch.version.cuda == '13.0'
        assert transformers.__version__ == '5.22.2' and vllm.__version__ == '0.34.0'
    if a.collective_mib:
        assert a.gpus > 1

    n = torch.cuda.device_count()
    assert n == a.gpus, (n, a.gpus)
    rank = int(os.environ.get('LOCAL_RANK', '0'))
    assert int(os.environ.get('WORLD_SIZE', '1')) == n, 'Use torchrun for multi-GPU communication checks'
    torch.cuda.set_device(rank)
    prop = torch.cuda.get_device_properties(rank)
    assert a.expect in prop.name, prop.name
    x = torch.ones((256, 256), device=f'cuda:{rank}', dtype=torch.bfloat16)
    y = x @ x
    torch.cuda.synchronize()
    assert bool((y == 256).all().item())
    print(json.dumps({'check': 'bf16-local', 'rank': rank, 'gpu': prop.name,
                      'cuda': torch.version.cuda, 'ok': True}), flush=True)
    if rank == 0:
        subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total,memory.free', '--format=csv'], check=True)
        subprocess.run(['nvidia-smi', 'topo', '-m'], check=True)
    collective = None
    if n > 1:
        import torch.distributed as dist
        dist.init_process_group('nccl', timeout=timedelta(seconds=90))
        value = torch.tensor(rank + 1, device=f'cuda:{rank}')
        dist.all_reduce(value)
        collective = int(value.item())
        assert collective == n * (n + 1) // 2
        if a.collective_mib:
            import time
            payload = torch.empty(a.collective_mib * 2**20 // 2, dtype=torch.bfloat16, device=f'cuda:{rank}')
            times = []
            for i in range(4):
                payload.fill_(rank + 1)
                torch.cuda.synchronize()
                t0 = time.monotonic()
                dist.all_reduce(payload)
                torch.cuda.synchronize()
                elapsed = time.monotonic() - t0
                assert bool((payload == collective).all().item())
                if i:
                    times.append(elapsed)
            print(json.dumps({'check': 'nccl-bf16', 'rank': rank, 'payload_mib': a.collective_mib,
                              'timings_s': times, 'expected_sum': collective, 'ok': True}), flush=True)
        dist.destroy_process_group()
    print(json.dumps({'check': 'bf16-gemm', 'rank': rank, 'cuda': torch.version.cuda,
                      'torch': torch.__version__, 'gpu': prop.name, 'visible': n,
                      'compute_capability': [prop.major, prop.minor], 'memory_bytes': prop.total_memory,
                      'nccl_sum': collective, 'ok': True}), flush=True)
    if a.extensions or a.model:
        import triton
        import vllm
        loaded = []
        for module in ('vllm._C', 'vllm._C_stable_libtorch'):
            try:
                importlib.import_module(module)
                loaded.append(module)
            except ImportError as exc:
                print(json.dumps({'module': module, 'import_error_type': type(exc).__name__}), flush=True)
        assert loaded, 'No vLLM native extension imported successfully'
        triton_check(torch, rank)
        print(json.dumps({'triton': triton.__version__, 'triton_cuda_kernel_ok': True,
                          'vllm': vllm.__version__, 'extensions': loaded}), flush=True)
    if a.model:
        assert n == 1, 'Run model smoke as a single-GPU process; TP workload has its own runner'
        from pathlib import Path
        assert Path(a.model, 'config.json').is_file(), 'Expected a local model snapshot'
        from vllm import LLM, SamplingParams
        engine = LLM(model=a.model, dtype='bfloat16', max_model_len=256, max_num_seqs=1, enforce_eager=True)
        output = engine.generate(['The next number after one is'], SamplingParams(temperature=0, max_tokens=1), use_tqdm=False)
        assert len(output) == 1 and len(output[0].outputs[0].token_ids) == 1
        print(json.dumps({'check': 'model-request', 'output_tokens': 1, 'ok': True}), flush=True)


if __name__ == '__main__':
    main()
