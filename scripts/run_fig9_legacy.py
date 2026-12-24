#!/usr/bin/env python3
"""Run pinned Fig. 9 in the explicitly labeled L20 compatibility environment."""
import argparse
import dataclasses
import functools
import hashlib
import json
import os
from pathlib import Path
import sys
from datetime import datetime, timezone

BASE = 'e2a69855bb0de3663abef45b182dbc20e01dac01'
ARCHIVE = '2d1cc7f12c913c7e93d958e808f4ead2588bd3a6dc3ea92dc11e1792477218e0'
WEIGHT = '15ee648709c5d878c254882ae9539ea8c7b2ea8b863a686b60a7feb76a117b5b'
DATA = {'sharegpt.json': '1a5074614b4ca53ab88a32ee26fe851de59e02ff1ad699b3d24a22057487bf76',
        'govreport.json': '359778bc1ca8f1ef0374f86b7fd434e2ce77513be5788be84f0cc744fe9aaa70'}


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('upstream', 'archive', 'checkpoint', 'datasets', 'output'):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    assert digest(a.archive) == ARCHIVE
    assert digest(a.checkpoint / 'model.safetensors') == WEIGHT
    for name, checksum in DATA.items():
        assert digest(a.datasets / name) == checksum, name
    import tarfile
    with tarfile.open(a.archive) as tf:
        for m in tf:
            if m.isfile() and '/paper-repro/results/' not in m.name:
                local = a.upstream / m.name.split('/', 1)[1]
                assert digest(local) == hashlib.sha256(tf.extractfile(m).read()).hexdigest(), m.name
    assert not a.output.exists()
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['INFERGEN_DATASETS_DIR'] = str(a.datasets.resolve())
    sys.path[:0] = [str(a.upstream.resolve()), str((a.upstream / 'paper-repro/scripts').resolve())]
    if sys.version_info[:2] == (3, 11):
        original = dataclasses.make_dataclass

        @functools.wraps(original)
        def make_dataclass(*args, module=None, **kwargs):
            item = original(*args, **kwargs)
            if module is not None:
                item.__module__ = module
            return item

        dataclasses.make_dataclass = make_dataclass
    import torch
    import transformers
    import infergen.runtime._native_rt
    import bench_fig9_cow
    assert torch.cuda.device_count() == 1 and 'L20' in torch.cuda.get_device_name()
    started = datetime.now(timezone.utc).isoformat()
    sys.argv = ['bench_fig9_cow.py', '--model-label', 'LFM2-2.6B', '--ckpt', str(a.checkpoint.resolve()),
                '--max-new-tokens', '128', '--out-json', str(a.output.resolve())]
    bench_fig9_cow.main()
    result = json.loads(a.output.read_text())
    counts = {'sharegpt_3turn': 96, 'overlap_50': 64, 'overlap_75': 64}
    assert set(result['workloads']) == set(counts)
    ready = []
    for name, entry in result['workloads'].items():
        assert entry['num_requests'] == counts[name]
        if all(entry[mode].get('wall_s', 0) > 0 and entry[mode].get('total_out_tokens', 0) > 0
               and entry[mode].get('scheduler_backend') == 'rust'
               for mode in ('none_paged', 'auto_cow_paged', 'none_dense_copy')):
            ready.append(name)
    receipt = {'source': 'independent_measurement' if ready else 'independent_attempt', 'kind': 'legacy_fig9_upstream_protocol',
               'upstream_sha': BASE, 'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__,
               'python': sys.version.split()[0], 'transformers': transformers.__version__, 'cuda': torch.version.cuda,
               'started_utc': started, 'finished_utc': datetime.now(timezone.utc).isoformat(),
               'valid_rust_workloads': ready, 'timed_repeats_per_arm': 1, 'results': result,
               'limits': 'Upstream protocol measures endpoint time once per arm, not the paper prefill and copy-byte metrics. Legacy stack and process-only Python 3.11 adaptation; raw error text must be reviewed before publishing.'}
    print('INFERGEN_COMPAT_FIG9_RECEIPT='+json.dumps(receipt, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
