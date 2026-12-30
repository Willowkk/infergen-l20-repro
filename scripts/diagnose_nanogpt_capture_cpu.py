#!/usr/bin/env python3
"""Compare the Figure 7 model's target-stack CPU plan and emission boundaries.

Keep the original seed, full transcribed model, token capture, and length.
This performs CPU compilation diagnostics only and never reports GPU timing.
"""
import argparse
import json
from pathlib import Path
import sys
import tempfile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('upstream', type=Path)
    p.add_argument('--model', required=True, choices=['NanoGPT41', 'NanoGPT85'])
    p.add_argument('--native-bf16', action='store_true', help='Diagnose the Figure 7 Native plan in BF16 on CPU; the vLLM emitter remains FP32.')
    a = p.parse_args()
    sys.path[:0] = [str(a.upstream.resolve()), str((a.upstream / 'paper-repro/scripts').resolve())]
    import torch
    from torch import nn
    from infergen.backends import vllm as backend
    from infergen.planning import synthesize_forward
    from infergen.runtime.batch.engine import can_batch_program, _unwrap_program
    from nanogpt_models import NanoGPT41, NanoGPT85
    torch.set_num_threads(8)
    if torch.cuda.is_available():
        raise RuntimeError('Run with CUDA_VISIBLE_DEVICES empty')
    cls = {'NanoGPT41': NanoGPT41, 'NanoGPT85': NanoGPT85}[a.model]
    torch.manual_seed(42)
    model = cls(dynamic_rope=True).eval()
    inp = torch.arange(16, dtype=torch.long) % 50304

    class NoHead(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, ids):
            return self.inner(ids)

    native_dtype = torch.bfloat16 if a.native_bf16 else torch.float32
    native_model = model
    if a.native_bf16:
        # Cast a separately constructed copy, preserving the FP32 parameters for emission.
        native_model = cls(dynamic_rope=True).eval()
        native_model.load_state_dict(model.state_dict())
        native_model.to(dtype=native_dtype)
    result = {'model': a.model, 'torch': torch.__version__, 'python': sys.version.split()[0],
              'scope': 'CPU graph and emission diagnostics only; no GPU inference', 'seed': 42, 'max_length': 16384,
              'native_dtype': str(native_dtype), 'emitter_dtype': str(next(model.parameters()).dtype),
              'capture_tokens': inp.numel()}
    try:
        prog = synthesize_forward(NoHead(native_model).eval(), inp, max_length=16384)
        result['native'] = {'mode': prog.describe().get('mode'), 'batch_eligible': can_batch_program(_unwrap_program(prog))}
    except (RuntimeError, ValueError, TypeError, AssertionError) as exc:
        result['native'] = {'error_type': type(exc).__name__, 'error': str(exc).splitlines()[0]}
    print('FIG7_CPU_NATIVE=' + json.dumps(result['native']), flush=True)
    try:
        with tempfile.TemporaryDirectory(prefix='infergen-fig7-diagnostic-') as tmp:
            path = backend.emit(tmp, model, inp, architecture='InferGen'+a.model, max_length=16384,
                                allow_unverified_numerics=True)
            result['vllm_emission'] = {'emitted_package': bool(path and Path(path).is_file())}
    except (RuntimeError, ValueError, TypeError, AssertionError) as exc:
        result['vllm_emission'] = {'error_type': type(exc).__name__, 'error': str(exc).splitlines()[0]}
    print('FIG7_CPU_DIAGNOSTIC=' + json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
