#!/usr/bin/env python3
"""Audit author NanoGPT handwritten Prefill vs full source using actual attention masks."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import sys

BASE = 'e2a69855bb0de3663abef45b182dbc20e01dac01'


def audit(cls, kind, inputs, build, torch):
    from torch.nn import functional as F
    model = cls(dynamic_rope=True).eval()
    weights = sum(p.numel() for p in model.parameters())
    source = F.scaled_dot_product_attention
    observed = []

    def watch(q, k, v, *args, **kwargs):
        mask = kwargs.get('attn_mask')
        if mask is not None:
            # Report last and penultimate query rows, not any private token values.
            observed.append({'q': int(q.shape[-2]), 'k': int(k.shape[-2]),
                             'last_keys': int(mask[..., -1, :].sum()),
                             'penultimate_keys': int(mask[..., -2, :].sum())})
        return source(q, k, v, *args, **kwargs)

    def run_one(ids, handwritten):
        F.scaled_dot_product_attention = watch
        try:
            observed.clear()
            with torch.inference_mode():
                if handwritten:
                    output = build(model, kind).generate_one(ids, 1, None)[0]
                else:
                    output = int(model(torch.tensor(ids))[-1].argmax())
            return list(observed), output
        finally:
            F.scaled_dot_product_attention = source

    rows = []
    for ids in inputs:
        refl, ref = run_one(ids, False)
        hwl, hw = run_one(ids, True)
        if len(refl) != len(hwl) or not refl:
            raise RuntimeError('mismatched or empty attention trace')
        relevant = [{'attention_ordinal': i, 'source': r, 'handwritten': h}
                    for i, (r,h) in enumerate(zip(refl,hwl)) if r != h]
        rows.append({'input_tokens':len(ids), 'attention_layers':len(refl), 'differing_attention_calls':relevant,
                     'prefill_argmax_equal':ref==hw})
    return {'model':kind, 'parameters':weights, 'results':rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('upstream', type=Path)
    p.add_argument('--handwritten-window-patch', type=Path, help='Apply only to a disposable copy of the author script.')
    a = p.parse_args()
    import runpy
    import shutil
    import subprocess
    import tempfile
    root = a.upstream.resolve(strict=True)
    git = ['git','-C',str(root)]
    if subprocess.check_output(git+['rev-parse','HEAD'],text=True).strip() != BASE or subprocess.check_output(git+['status','--porcelain','--untracked-files=no']):
        raise RuntimeError('use the unmodified, pinned author tree')
    folder = root/'paper-repro/scripts'
    sys.path[:0] = [str(root),str(folder)]
    import torch
    from nanogpt_models import NanoGPT41, NanoGPT85
    from bench_fig7_unsupported import build_handwritten_nanogpt_decoder
    if torch.version.cuda is not None:
        raise RuntimeError('use the designated CPU build')
    torch.set_num_threads(4)
    rng = torch.Generator().manual_seed(1157)
    inputs = [torch.randint(0,50304,(n,),generator=rng).tolist() for n in (127,128,129,256,1025)]
    def run(build):
        # Reset separately, so both paths instantiate the authors' same per-model seed.
        torch.manual_seed(42)
        result = []
        for model in (NanoGPT41,NanoGPT85):
            torch.manual_seed(42)
            result.append(audit(model,model.__name__,inputs,build,torch))
        return result

    results = run(build_handwritten_nanogpt_decoder)
    output = {'schema_version':1,'run_id':'cpu-fig7-nanogpt-handwritten-window-01','upstream_sha':BASE,
              'source':'independent_cpu_model_diagnostic','scope':'Original standalone random-weight author models and original or explicitly patched handwritten Prefill, CPU FP32. Synthetic input only; not timing or L20.',
              'torch':torch.__version__,'threads':4,'model_seed':42,'input_seed':1157,
              'source_files':{name:hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in ('bench_fig7_unsupported.py','nanogpt_models.py')},
              'models':results}
    if a.handwritten_window_patch:
        with tempfile.TemporaryDirectory(prefix='fig7-handwritten-') as d:
            overlay = Path(d)
            target = overlay/'paper-repro/scripts/bench_fig7_unsupported.py'
            target.parent.mkdir(parents=True)
            shutil.copyfile(folder/target.name,target)
            patch = a.handwritten_window_patch.resolve(strict=True)
            subprocess.run(['patch','-p1','-i',str(patch)],cwd=overlay,check=True,stdout=sys.stderr)
            build = runpy.run_path(str(target))['build_handwritten_nanogpt_decoder']
            assert inspect.getfile(build) == str(target)
            output['patch_sha256'] = hashlib.sha256(patch.read_bytes()).hexdigest()
            output['patched_models'] = run(build)
    print(json.dumps(output,indent=2,allow_nan=False))


if __name__ == '__main__':
    main()
