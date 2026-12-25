#!/usr/bin/env python3
"""Generate one real token from a verified local snapshot in a spawn-safe entrypoint."""
import argparse
import json
import os
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('snapshot', type=Path)
    p.add_argument('--tp', type=int, choices=(1, 4), default=1)
    p.add_argument('--generated-arch', help='Registered generated architecture from an emitted directory on PYTHONPATH')
    args = p.parse_args()
    snapshot = args.snapshot.resolve(strict=True)
    if not (snapshot / 'config.json').is_file():
        p.error('expected a verified local snapshot containing config.json')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'

    import torch
    import vllm

    if torch.cuda.device_count() != args.tp:
        raise RuntimeError('number of visible GPUs must equal requested TP size')
    devices = [torch.cuda.get_device_name(i) for i in range(args.tp)]
    if any('L20' not in name for name in devices):
        raise RuntimeError('all visible GPUs must be NVIDIA L20')
    overrides = {'hf_overrides': {'architectures': [args.generated_arch]}} if args.generated_arch else {}
    engine = vllm.LLM(model=str(snapshot), dtype='bfloat16', max_model_len=256,
                      max_num_seqs=1, enforce_eager=True, tensor_parallel_size=args.tp, **overrides)
    output = engine.generate(['The next number after one is'],
                             vllm.SamplingParams(temperature=0, max_tokens=1), use_tqdm=False)
    if len(output) != 1 or len(output[0].outputs) != 1 or len(output[0].outputs[0].token_ids) != 1:
        raise RuntimeError('native vLLM did not return exactly one generated token')
    print('INFERGEN_VLLM_MODEL_SMOKE=' + json.dumps({'gpu': devices, 'tp': args.tp,
          'output_tokens': 1, 'torch': torch.__version__, 'cuda': torch.version.cuda,
          'vllm': vllm.__version__, 'generated_arch': args.generated_arch}), flush=True)


if __name__ == '__main__':
    main()
