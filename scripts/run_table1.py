#!/usr/bin/env python3
"""Run the pinned upstream Table 1 / Fig. 8a–b path without the unrelated 8c–d run."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

BASE = 'e2a69855bb0de3663abef45b182dbc20e01dac01'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def reverse_table1_arms(source):
    """Move whole pinned blocks; leave every warm-up and timed statement unchanged."""
    a = '    recompute_res = {}\n'
    b = '    # 2. InferGen incremental (native single-sequence program on CUDA BF16)\n'
    c = '    return {\n        "recompute_torch_compile": recompute_res,\n'
    if any(source.count(x) != 1 for x in (a, b, c)):
        raise ValueError('unexpected pinned Table 1 arm boundaries')
    j, k, end = (source.index(x) for x in (a, b, c))
    if not j < k < end:
        raise ValueError('unexpected original Table 1 arm order')
    return source[:j] + a + source[k:end] + source[j + len(a):k] + source[end:]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--upstream', required=True, type=Path)
    p.add_argument('--ckpt', required=True, type=Path)
    p.add_argument('--revision', required=True)
    p.add_argument('--snapshot-manifest', required=True, type=Path)
    p.add_argument('--model', choices=['Qwen3-8B', 'LFM2-2.6B'], required=True)
    p.add_argument('--datasets', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--length', type=int, choices=[512, 2048, 8192], required=True)
    p.add_argument('--require-three-rounds', action='store_true', help='Disable only the upstream 200-second early break; fail if either arm has fewer than three rounds')
    p.add_argument('--incremental-first', action='store_true', help='Run both original arms in reverse order to retain the short arm if the worker is interrupted')
    p.add_argument('--compatibility-python311', action='store_true', help='Enable the process-local Python 3.11 dataclass shim')
    a = p.parse_args()
    if a.compatibility_python311:
        if sys.version_info[:2] != (3, 11):
            p.error('the compatibility shim is only for Python 3.11')
        import dataclasses
        from functools import wraps
        original = dataclasses.make_dataclass

        @wraps(original)
        def make_dataclass(*args, module=None, **kwargs):
            item = original(*args, **kwargs)
            if module is not None:
                item.__module__ = module
            return item

        dataclasses.make_dataclass = make_dataclass
    upstream = a.upstream.resolve(strict=True)
    out = a.out.resolve()
    assert upstream not in out.parents and not out.exists(), out
    archive = os.environ.get('INFERGEN_VERIFIED_UPSTREAM_ARCHIVE')
    if archive:
        expected = '2d1cc7f12c913c7e93d958e808f4ead2588bd3a6dc3ea92dc11e1792477218e0'
        assert digest(Path(archive)) == expected, 'upstream archive digest mismatch'
        import tarfile
        with tarfile.open(archive, 'r:gz') as tf:
            for member in tf.getmembers():
                if member.isfile() and '/paper-repro/results/' not in member.name:
                    local = upstream / member.name.split('/', 1)[1]
                    assert hashlib.sha256(tf.extractfile(member).read()).hexdigest() == digest(local), local.name
    else:
        assert subprocess.check_output(['git', '-C', str(upstream), 'rev-parse', 'HEAD'], text=True).strip() == BASE
        assert not subprocess.check_output(['git', '-C', str(upstream), 'status', '--porcelain', '--untracked-files=no'])
    ds = a.datasets.resolve(strict=True)
    govreport_sha = digest(ds / 'govreport.json')
    if govreport_sha != '359778bc1ca8f1ef0374f86b7fd434e2ce77513be5788be84f0cc744fe9aaa70':
        raise ValueError('GovReport tokenization input failed its pinned digest')
    os.environ['INFERGEN_DATASETS_DIR'] = str(ds)
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    sys.path[:0] = [str(upstream), str(upstream / 'paper-repro/scripts')]
    if a.require_three_rounds or a.incremental_first:
        import types
        script = upstream / 'paper-repro/scripts/bench_table1_fig8.py'
        source = script.read_text()
        if a.require_three_rounds:
            early_break = '                    if wall > 200.0 and r == 0:\n                        break\n'
            if source.count(early_break) != 1:
                raise ValueError('unexpected upstream recompute guard')
            source = source.replace(early_break, '')
        if a.incremental_first:
            source = reverse_table1_arms(source)
        module = types.ModuleType('infergen_table1_pinned')
        module.__file__ = str(script)
        exec(compile(source, str(script), 'exec'), module.__dict__)
        bench_table1_and_fig8ab = module.bench_table1_and_fig8ab
    else:
        from bench_table1_fig8 import bench_table1_and_fig8ab
    import torch
    import transformers
    if not a.compatibility_python311 and (sys.version_info[:2] != (3,12) or torch.__version__ != '2.14.0+cu130'
            or torch.version.cuda != '13.0' or transformers.__version__ != '5.22.2'):
        raise ValueError('target Table 1 software did not match the pinned Python, Torch, CUDA and Transformers')
    assert torch.cuda.device_count() == 1 and 'L20' in torch.cuda.get_device_name(0)
    ckpt = str(a.ckpt.resolve(strict=True))
    from verify_snapshot import verify
    snapshot = verify(a.snapshot_manifest, Path(ckpt))
    if snapshot['revision'] != a.revision or snapshot['model'].split('/')[-1].casefold() != a.model.casefold():
        raise ValueError('checkpoint revision or model differs from requested experiment')
    torch.cuda.reset_peak_memory_stats()
    started = datetime.now(timezone.utc).isoformat()
    measured = bench_table1_and_fig8ab(ckpt, a.model, [a.length], 3)
    key = str(a.length)
    arms = ('recompute_torch_compile', 'infergen_incremental_native')
    counts = {k: len(measured[k][key]['round_latency_s']) for k in arms}
    med = [measured[k][key]['median_latency_s'] for k in arms]
    receipt = dict(source='independent_measurement', schema_version=1, upstream_sha=BASE, model=a.model,
                   revision=a.revision, gpu=torch.cuda.get_device_name(0), torch=torch.__version__, python=sys.version.split()[0],
                   cuda=torch.version.cuda, transformers=transformers.__version__, input_tokens=a.length,
                   output_tokens_per_request=128, requests=8, batch=1, dtype='BF16',
                   kind='legacy_stack_table1_protocol' if a.compatibility_python311 else 'target_stack_table1_protocol',
                   inputs={'requests':8,'prompt_tokens':a.length,'output_tokens':128,'batch':1,'dtype':'BF16'},
                   rounds=counts, paired_ratio=med[0]/med[1] if min(counts.values())==3 else None,
                   upstream_early_stop_disabled=a.require_three_rounds,
                   arm_order=list(reversed(arms)) if a.incremental_first else list(arms),
                   checkpoint_manifest_sha256=digest(a.snapshot_manifest), reference_result=measured,
                   upstream_native_allows_unverified_numerics=True,
                   recompute_attention='sdpa', synthesis_input_attention='eager',
                   govreport_sha256=govreport_sha, started_at=started,
                   finished_at=datetime.now(timezone.utc).isoformat(), status='Completed' if min(counts.values()) >= 3 else 'Partial',
                   round_counts=counts, peak_allocator_allocated_bytes=torch.cuda.max_memory_allocated(),
                   peak_allocator_reserved_bytes=torch.cuda.max_memory_reserved(), upstream_result=measured)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x') as f:
        json.dump(receipt, f, indent=2, allow_nan=False)
        f.write('\n')
    # Avoid losing completed data to a temporary container filesystem. This receipt contains no prompts.
    print('INFERGEN_TABLE1_RECEIPT=' + json.dumps(receipt, allow_nan=False), flush=True)
    if a.require_three_rounds and min(counts.values()) != 3:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
