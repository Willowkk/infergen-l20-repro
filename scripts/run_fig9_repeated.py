#!/usr/bin/env python3
"""Independent Fig. 9 supplement: repeat the upstream workload, with pool evidence."""
import argparse
import functools
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys

UPSTREAM_SHA = 'e2a69855bb0de3663abef45b182dbc20e01dac01'
BUDGET = 8 * 2**30


def tensor_leaves(obj):
    if isinstance(obj, dict):
        for value in obj.values():
            yield from tensor_leaves(value)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            yield from tensor_leaves(value)
    elif hasattr(obj, 'untyped_storage'):
        yield obj


def distinct_bytes(obj):
    stores = {}
    for tensor in tensor_leaves(obj):
        store = tensor.untyped_storage()
        stores[(str(tensor.device), store.data_ptr())] = store.nbytes()
    return sum(stores.values())


def capture_pool(engine):
    active = [getattr(engine, name) for name in ('_kv_pools', '_dkv_pools', '_ring_pools', '_gd_pools', '_fixed_pools')]
    prefix = engine._prefix_pool
    snapshot = [] if prefix is None else [getattr(prefix, name) for name in ('snap_dense_kv', 'snap_ring_kv', 'snap_rings', 'snap_gds', 'snap_fixed')]
    return {'active_backing_bytes': distinct_bytes(active), 'snapshot_backing_bytes': distinct_bytes(snapshot),
            'combined_backing_bytes': distinct_bytes([active, snapshot]), 'slots': engine.max_slots,
            'snapshot_slots': 0 if prefix is None else prefix.num_snapshot_slots}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('upstream', type=Path)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('datasets', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--model', required=True, choices=('LFM2-2.6B', 'Qwen3-8B'))
    p.add_argument('--verified-archive', type=Path, required=True,
                   help='Original SHA-pinned upstream tarball; its extracted tree may differ only by the Python 3.11 patch')
    p.add_argument('--isolated-round', type=int, choices=(1, 2, 3),
                   help='Run one numbered round in this process. Start three independent child processes on the same GPU to avoid retaining previous-round GPU allocations.')
    p.add_argument('--snapshot-slots', type=int, choices=(32, 128),
                   help='Separate LFM2 sensitivity test; set only for one isolated round, never for the reference run.')
    p.add_argument('--phase-diagnostic', action='store_true',
                   help='Instrument the measured call on the pinned Rust runtime. Use separate outputs; changes timing overhead.')
    a = p.parse_args()
    if a.phase_diagnostic and a.isolated_round is None:
        p.error('--phase-diagnostic requires a single isolated round')
    if a.snapshot_slots is not None and (a.model != 'LFM2-2.6B' or a.isolated_round is None):
        p.error('--snapshot-slots requires the LFM2 model and a single isolated round')
    base = a.upstream.resolve(strict=True)
    import tarfile
    archive_sha = '2d1cc7f12c913c7e93d958e808f4ead2588bd3a6dc3ea92dc11e1792477218e0'
    with a.verified_archive.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != archive_sha:
            raise ValueError('upstream archive hash mismatch')
    with tarfile.open(a.verified_archive) as archive:
        for item in archive:
            if item.isfile() and '/paper-repro/results/' not in item.name:
                name = item.name.split('/', 1)[1]
                original = archive.extractfile(item).read()
                candidate = (base / name).read_bytes()
                if candidate != original and not (sys.version_info[:2] == (3, 11) and name == 'infergen/ir.py' and
                        hashlib.sha256(candidate).hexdigest() == 'cd38f0342f6d8c286ada5932c54ff3f4710dc179c9e83427b2a4595cad71391b'):
                    raise ValueError('unexpected source difference: '+name)
    ckpt = a.checkpoint.resolve(strict=True)
    if a.model == 'LFM2-2.6B':
        with (ckpt / 'model.safetensors').open('rb') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest() != '15ee648709c5d878c254882ae9539ea8c7b2ea8b863a686b60a7feb76a117b5b':
                raise ValueError('LFM2 checkpoint hash mismatch')
    else:
        from verify_snapshot import verify
        manifest = Path(__file__).resolve().parents[1] / 'configs/qwen3-8b-snapshot.json'
        verify(manifest, ckpt)
    out = a.output.resolve()
    if out.is_relative_to(base):
        p.error('put output outside the upstream tree')
    os.environ['INFERGEN_DATASETS_DIR'] = str(a.datasets.resolve(strict=True))
    for f, expected in [('sharegpt.json','1a5074614b4ca53ab88a32ee26fe851de59e02ff1ad699b3d24a22057487bf76'),
                        ('govreport.json','359778bc1ca8f1ef0374f86b7fd434e2ce77513be5788be84f0cc744fe9aaa70')]:
        with (a.datasets / f).open('rb') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest() != expected:
                raise ValueError('workload hash mismatch: '+f)
    sys.path[:0] = [str(base), str(base / 'paper-repro/scripts')]
    import torch
    import transformers
    from infergen.runtime.batch import NativeBatchEngine
    from infergen.runtime.batch import prefix_pool
    if torch.cuda.device_count() != 1 or 'L20' not in torch.cuda.get_device_name():
        raise RuntimeError('requires one NVIDIA L20')
    out.mkdir(mode=0o700)
    ctor = NativeBatchEngine.__init__
    copy = prefix_pool._d2d_copy_tensor
    rounds = (a.isolated_round,) if a.isolated_round else range(1, 4)
    for round_idx in rounds:
        pools = []
        counter = 0
        generate = NativeBatchEngine.generate

        def metered_copy(dst, src, rt, stream_ptr):
            nonlocal counter
            result = copy(dst, src, rt, stream_ptr)
            counter += src.numel() * src.element_size()
            return result

        @functools.wraps(ctor)
        def configured(engine, *args, **kwargs):
            opts = {'scheduler': 'rust', 'kv_cache_memory_bytes': BUDGET}
            if a.snapshot_slots is not None:
                if kwargs.get('enable_prefix_cache'):
                    opts['prefix_snapshot_slots'] = a.snapshot_slots
            ctor(engine, *args, **kwargs, **opts)
            backing = capture_pool(engine)
            if a.snapshot_slots is not None and engine.prefix_cache_enabled and backing['snapshot_slots'] != a.snapshot_slots:
                raise RuntimeError('actual snapshot pool did not use the requested slot count')
            pools.append({'prefix_enabled': engine.prefix_cache_enabled, 'backing': backing, 'calls': []})

        @functools.wraps(generate)
        def measured(engine, *args, **kwargs):
            before = counter
            call = {'requests': len(args[0])}
            if a.phase_diagnostic and pools[-1]['calls']:
                from fig9_phase_meter import measure_phases
                with measure_phases(engine) as phases:
                    result = generate(engine, *args, **kwargs)
                call['phase_diagnostic'] = phases
            else:
                result = generate(engine, *args, **kwargs)
            call['snapshot_d2d_helper_bytes'] = counter-before
            pools[-1]['calls'].append(call)
            return result

        target = out / f'round-{round_idx:02}.json'
        before_argv = sys.argv
        prefix_pool._d2d_copy_tensor = metered_copy
        NativeBatchEngine.__init__ = configured
        NativeBatchEngine.generate = measured
        try:
            file = base / 'paper-repro/scripts/bench_fig9_cow.py'
            sys.argv = [str(file), '--model-label', a.model, '--ckpt', str(a.checkpoint.resolve(strict=True)),
                        '--max-new-tokens', '128', '--out-json', str(target)]
            runpy.run_path(str(file), run_name='__main__')
        finally:
            sys.argv = before_argv
            prefix_pool._d2d_copy_tensor = copy
            NativeBatchEngine.__init__ = ctor
            NativeBatchEngine.generate = generate
        rows = json.loads(target.read_text())
        modes = {'none_paged','auto_cow_paged','none_dense_copy'}
        counts = {'sharegpt_3turn':96, 'overlap_50':64, 'overlap_75':64}
        workloads = rows['workloads']
        valid = (set(workloads)==set(counts) and len(pools)==9 and
                 all(len(pool['calls'])==2 for pool in pools) and all(
                     wl['num_requests']==counts[k] and modes <= wl.keys() and all(
                         wl[mode].get('wall_s',0)>0 and wl[mode].get('total_out_tokens',0)>0 and
                         wl[mode].get('scheduler_backend')=='rust' for mode in modes)
                     for k,wl in workloads.items()))
        receipt = {'upstream_sha': UPSTREAM_SHA, 'model': a.model, 'round': round_idx, 'valid': valid,
                   'torch': torch.__version__, 'transformers': transformers.__version__, 'gpu': torch.cuda.get_device_name(),
                   'kv_planner_budget_bytes': BUDGET, 'pools_in_upstream_order': pools,
                   'snapshot_slot_intervention': a.snapshot_slots, 'phase_diagnostic': a.phase_diagnostic,
                   'scope': 'KV planner cap only; snapshot pool is separate. Counts logical payload of explicit snapshot D2D helper calls, not all COW, memcpy traffic, or device I/O.'}
        (out / f'round-{round_idx:02}-pools.json').write_text(json.dumps(receipt, indent=2)+'\n')
        print('INFERGEN_FIG9_ROUND='+json.dumps({'metadata': receipt, 'result': rows}), flush=True)
        if not valid:
            raise RuntimeError('a workload arm did not produce a valid Rust-timed result')


if __name__ == '__main__':
    main()
