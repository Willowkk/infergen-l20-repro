#!/usr/bin/env python3
"""Run a strict Figure 11(c–d) SGLang pair without publishing private tokens."""
import argparse
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

from fig6_divergence import summarize
from verify_snapshot import verify

WORKLOADS = {'sharegpt': (256, 512), 'govreport': (64, 256)}
DATA_SHA = {'sharegpt': '1a5074614b4ca53ab88a32ee26fe851de59e02ff1ad699b3d24a22057487bf76',
            'govreport': '359778bc1ca8f1ef0374f86b7fd434e2ce77513be5788be84f0cc744fe9aaa70'}
UPSTREAM = 'e2a69855bb0de3663abef45b182dbc20e01dac01'
UPSTREAM_TARBALL = '2d1cc7f12c913c7e93d958e808f4ead2588bd3a6dc3ea92dc11e1792477218e0'


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verify_inputs(a):
    if a.upstream_archive:
        import tarfile
        if digest(a.upstream_archive) != UPSTREAM_TARBALL:
            raise ValueError('wrong fixed upstream archive')
        with tarfile.open(a.upstream_archive) as tar:
            for x in tar:
                if x.isfile() and '/paper-repro/results/' not in x.name:
                    relative = x.name.split('/',1)[1]
                    if (a.upstream/relative).read_bytes() != tar.extractfile(x).read():
                        raise ValueError(f'upstream source differs: {relative}')
    else:
        cmd=['git','-C',str(a.upstream)]
        sha=subprocess.check_output(cmd+['rev-parse','HEAD'],text=True).strip()
        if sha != UPSTREAM or subprocess.check_output(cmd+['status','--porcelain','--untracked-files=no']):
            raise ValueError('need the pinned, unmodified upstream source')
    for w in a.workloads:
        if digest(a.datasets/f'{w}.json') != DATA_SHA[w]:
            raise ValueError(f'pinned workload digest mismatch: {w}')
    snap=verify(a.snapshot_manifest,a.ckpt)
    if snap['model'] not in ('Qwen/Qwen3-8B','LiquidAI/LFM2-2.6B'):
        raise ValueError('model not in Figure 11')
    return snap


def digest_json(value):
    return hashlib.sha256(json.dumps(value, separators=(',', ':')).encode()).hexdigest()


def save(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def outputs(rows, prompts, cap):
    if not isinstance(rows, list) or len(rows) != len(prompts):
        raise ValueError('wrong number of SGLang outputs')
    seq = [o['output_ids'] for o in rows]
    if any(not isinstance(x, list) or not 0 < len(x) <= cap or
           any(type(t) is not int or t < 0 for t in x) or
           o['meta_info']['completion_tokens'] != len(x) for x, o in zip(seq, rows)):
        raise ValueError('invalid output token accounting')
    return seq


def run_arm(a):
    out = a.out / a.arm
    out.mkdir(mode=0o700)
    status = out / 'plugin.json'
    marker = out / 'forward.txt'
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', SGLANG_PLUGINS='infergen',
                      INFERGEN_DATASETS_DIR=str(a.datasets), XDG_CACHE_HOME=str(out/'cache'),
                      INFERGEN_SGLANG_STATUS=str(status), INFERGEN_SGLANG_FORWARD_MARKER=str(marker))
    for v in ('INFERGEN_SGLANG_ALLOW_FALLBACK', 'SGLANG_EXTERNAL_MODEL_PACKAGE', 'INFERGEN_SGLANG_ENABLE'):
        os.environ.pop(v, None)
    generated = a.arm == 'infergen'
    if generated:
        os.environ['INFERGEN_SGLANG_ENABLE'] = '1'
    sys.path.insert(0, str(a.upstream/'paper-repro'/'scripts'))
    from vllm_helper import load_workload_prompts
    import torch
    import sglang
    import transformers
    assert torch.__version__ == '2.14.1+cu130' and torch.version.cuda == '13.0'
    assert transformers.__version__ == '5.19.0' and md.version('sglang') == '0.5.23'
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_name(0) == 'NVIDIA L20'
    assert [ep.value for ep in md.entry_points(group='sglang.srt.plugins') if ep.name == 'infergen'] == ['infergen.backends.sglang:register']
    tok = transformers.AutoTokenizer.from_pretrained(a.ckpt)
    engine = sglang.Engine(model_path=str(a.ckpt), dtype='bfloat16', context_length=16384,
                           mem_fraction_static=.85, max_running_requests=128)
    try:
        for workload in a.workloads:
            prompts, cap = load_workload_prompts(workload, tok, max_model_len=16384)
            assert (len(prompts),cap) == WORKLOADS[workload]
            params = {'temperature': 0.0, 'max_new_tokens': cap}
            if engine.flush_cache().success is not True:
                raise RuntimeError('cache reset before warmup failed')
            engine.generate(input_ids=prompts[:8], sampling_params=params)
            if generated:
                assert json.loads(status.read_text())['emitted'] is True and marker.stat().st_size > 0
            else:
                assert not status.exists() and not marker.exists()
            rounds = []
            for i in range(3):
                if engine.flush_cache().success is not True:
                    raise RuntimeError('cache reset before measured round failed')
                torch.cuda.synchronize()
                t = time.perf_counter()
                rows = engine.generate(input_ids=prompts, sampling_params=params)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - t
                seq = outputs(rows, prompts, cap)
                count = sum(map(len, seq))
                rec = dict(round=i+1, wall_s=elapsed, output_tokens=count, throughput_tok_s=count/elapsed)
                rounds.append(rec)
                if i == 0:
                    save(out/f'{workload}-tokens-private.json',seq)
                print('INFERGEN_FIG11_SGLANG_ROUND='+json.dumps(dict(arm=a.arm, workload=workload, **rec)), flush=True)
            save(out/f'{workload}.json', dict(prompt_sha256=digest_json(prompts), requests=len(prompts),
                 warmup_requests=8, max_output_tokens=cap, confirmed_cache_resets=4,
                 generated_forward_observed=generated, rounds=rounds,
                 median_tok_s=median(r['throughput_tok_s'] for r in rounds)))
    finally:
        engine.shutdown()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--upstream', type=Path, required=True)
    p.add_argument('--upstream-archive', type=Path)
    p.add_argument('--snapshot-manifest', type=Path, required=True)
    p.add_argument('--ckpt', type=Path, required=True)
    p.add_argument('--datasets', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workloads', nargs='+', choices=tuple(WORKLOADS), required=True)
    p.add_argument('--arm', choices=('native','infergen'))
    a = p.parse_args()
    assert len(set(a.workloads)) == len(a.workloads)
    for k in ('upstream','ckpt','datasets','out'):
        setattr(a,k,getattr(a,k).resolve())
    os.umask(0o077)
    if a.arm:
        run_arm(a)
        return
    snap=verify_inputs(a)
    a.out.mkdir(mode=0o700)
    for arm in ('native','infergen'):
        subprocess.run([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], '--arm', arm], check=True)
    for w in a.workloads:
        records = {arm:json.loads((a.out/arm/f'{w}.json').read_text()) for arm in ('native','infergen')}
        left,right = records.values()
        assert left['prompt_sha256'] == right['prompt_sha256']
        assert [x['generated_forward_observed'] for x in (left,right)] == [False,True]
        a_tokens,b_tokens = [json.loads((a.out/arm/f'{w}-tokens-private.json').read_text()) for arm in records]
        result = dict(upstream_sha=UPSTREAM, gpu='NVIDIA L20', workload=w, model=snap['model'],
                      model_revision=snap['revision'], checkpoint_manifest_sha256=digest(a.snapshot_manifest),
                      workload_sha256=DATA_SHA[w],
                      software=dict(torch='2.14.1+cu130',transformers='5.19.0',sglang='0.5.23'),
                      arms=records, throughput_ratio=right['median_tok_s']/left['median_tok_s'],
                      greedy_agreement=summarize(a_tokens,b_tokens,w),
                      protocol='Author workloads and engine settings, three rounds; confirmed cache resets and plugin forward required. Not the original RTX 5090. Verify terminal Pod separately.')
        save(a.out/f'{w}-pair.json',result)
        print('INFERGEN_FIG11_SGLANG_PAIR='+json.dumps(result),flush=True)


if __name__ == '__main__':
    main()
