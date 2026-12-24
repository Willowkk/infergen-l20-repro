#!/usr/bin/env python3
"""Supplemental same-token check for the pinned NanoGPT transcriptions, not Fig. 7."""
import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('upstream', type=Path)
    args = parser.parse_args()
    assert hashlib.sha256(args.archive.read_bytes()).hexdigest() == '2d1cc7f12c913c7e93d958e808f4ead2588bd3a6dc3ea92dc11e1792477218e0'
    import tarfile
    folder = args.upstream / 'paper-repro/scripts'
    with tarfile.open(args.archive) as tf:
        for name in ('nanogpt_models.py', 'bench_fig7_unsupported.py', 'vllm_helper.py'):
            member, = (m for m in tf.getmembers() if m.name.endswith('/paper-repro/scripts/'+name))
            assert (folder/name).read_bytes() == tf.extractfile(member).read()
    sys.path.insert(0, str(folder))
    import torch
    from nanogpt_models import NanoGPT41, NanoGPT85
    from bench_fig7_unsupported import build_handwritten_nanogpt_decoder

    assert torch.cuda.device_count() == 1 and 'L20' in torch.cuda.get_device_name(0)
    torch.manual_seed(42)
    rng = torch.Generator().manual_seed(10)
    prompts = [torch.randint(0, 50304, (128,), generator=rng).tolist() for _ in range(4)]
    result = {'experiment': 'supplemental_nanogpt_handwritten_vs_eager',
              'source': 'independent_measurement', 'torch': torch.__version__,
              'gpu': torch.cuda.get_device_name(0), 'cuda': torch.version.cuda,
              'inputs': 'four seeded synthetic token prompts, 128 tokens each',
              'dtype': 'BF16', 'batch': 1, 'output_tokens_per_request': 16,
              'warmup': 1, 'rows': []}
    for cls in (NanoGPT41, NanoGPT85):
        model = cls(dynamic_rope=True).eval().to(device='cuda', dtype=torch.bfloat16)
        decoder = build_handwritten_nanogpt_decoder(model, cls.__name__)

        def eager():
            seqs = []
            for ids in prompts:
                seq = torch.tensor(ids, device='cuda')
                for _ in range(16):
                    seq = torch.cat((seq, model(seq)[-1:].argmax(dim=-1)))
                seqs.append(seq[-16:].tolist())
            return seqs

        def handwritten():
            return [decoder.generate_one(ids, 16, None) for ids in prompts]

        rounds = {f.__name__: [] for f in (eager, handwritten)}
        with torch.inference_mode():
            outputs = eager(), handwritten()
            assert all(len(rows) == 4 and all(len(x) == 16 for x in rows) for rows in outputs)
            for i in range(3):
                for fn in ((eager, handwritten) if i % 2 == 0 else (handwritten, eager)):
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    observed = fn()
                    torch.cuda.synchronize()
                    rounds[fn.__name__].append(time.perf_counter() - t)
                    assert observed == outputs[0 if fn is eager else 1]
        a, b = outputs
        result['rows'].append({'model': cls.__name__, 'seconds': rounds,
                               'first_token_equal': sum(x[0] == y[0] for x, y in zip(a, b)),
                               'sequence_equal': sum(x == y for x, y in zip(a, b)),
                               'eager_over_handwritten_median': statistics.median(rounds['eager']) / statistics.median(rounds['handwritten'])})
        print('INFERGEN_NANOGPT_SUPPLEMENT=' + json.dumps(result, allow_nan=False), flush=True)
        del decoder, model
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
