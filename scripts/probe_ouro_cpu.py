#!/usr/bin/env python3
"""Probe the pinned Ouro model without editing its code or the official checkout."""
import argparse
import json
from pathlib import Path
import resource
import sys

from verify_snapshot import verify


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('upstream', type=Path)
    p.add_argument('manifest', type=Path)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('--fp32-load-only', action='store_true', help='Use a verified process memory guard')
    a = p.parse_args()
    snapshot = verify(a.manifest, a.checkpoint)
    if snapshot['model'] != 'ByteDance/Ouro-2.6B':
        p.error('expected the pinned Ouro snapshot')
    sys.path[:0] = [str(a.upstream.resolve()), str((a.upstream / 'paper-repro/scripts').resolve())]
    import torch
    import transformers
    from bench_fig7_ouro import _load_ouro_shimmed
    torch.set_num_threads(8)
    if torch.cuda.is_available():
        raise RuntimeError('CPU-only experiment')
    dtype = torch.float32 if a.fp32_load_only else torch.bfloat16
    print('OURO_PROBE_ENV=' + json.dumps({'torch':torch.__version__, 'transformers':transformers.__version__,
        'revision':snapshot['revision'], 'files_verified':snapshot['files_verified'], 'dtype':str(dtype),
        'uses_upstream_fig7_shims':True}), flush=True)
    with torch.inference_mode():
        model, cfg = _load_ouro_shimmed(str(a.checkpoint.resolve()), dtype=dtype, attn_implementation='eager')
        print('OURO_PROBE_LOADED=' + json.dumps({'layers':cfg.num_hidden_layers,'loop_steps':cfg.total_ut_steps}), flush=True)
        if a.fp32_load_only:
            return
        out = model(torch.arange(16).unsqueeze(0), use_cache=False)
        logits = (out[0] if isinstance(out, tuple) else out).logits
        if list(logits.shape[:2]) != [1,16] or not bool(torch.isfinite(logits).all()):
            raise RuntimeError('invalid full-weight CPU forward result')
        print('OURO_CPU_PROBE=' + json.dumps({'scope':'CPU BF16 forward only; not a Table 5 or Figure 7 measurement',
              'logits_shape':list(logits.shape),'max_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}), flush=True)


if __name__ == '__main__':
    main()
