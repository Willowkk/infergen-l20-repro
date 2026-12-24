#!/usr/bin/env python3
"""Count real aten.copy_ payloads for a pinned InferGen CPU block allocator.

This is a mechanism supplement, not Figure 9, DRAM bus traffic, or device I/O.
Run with PYTHONPATH pointing to the verified upstream checkout/archive.
"""
import argparse
import json
import os
import platform
import re
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from infergen.runtime.paged import BlockAllocator


class Copies(TorchDispatchMode):
    def __init__(self, backing):
        super().__init__()
        self.backing = backing.untyped_storage().data_ptr()
        self.bytes = {'history_payload_bytes': 0, 'new_payload_bytes': 0}
        self.calls = {'history_copy_calls': 0, 'new_copy_calls': 0}

    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
        if op is torch.ops.aten.copy_.default:
            dst, src = args[:2]
            assert dst.shape == src.shape and dst.dtype == src.dtype
            history = src.untyped_storage().data_ptr() == self.backing
            self.bytes['history_payload_bytes' if history else 'new_payload_bytes'] += dst.numel() * dst.element_size()
            self.calls['history_copy_calls' if history else 'new_copy_calls'] += 1
        return op(*args, **(kwargs or {}))

    def record(self):
        return self.bytes | self.calls


def run(length):
    page_rows, widths, dtype = 16, 1024, torch.bfloat16
    row_bytes = widths * torch.empty((), dtype=dtype).element_size()
    pages = length // page_rows
    entry = {'operand': 'kv', 'blocks': pages, 'blocks_at_capacity': pages + 2,
             'row_shape': (widths,), 'row_elements': widths, 'row_bytes': row_bytes,
             'dtype': dtype, 'device': torch.device('cpu'), 'axis': 0, 'rows': length}
    table = {'block_rows': page_rows, 'operands': [entry]}
    alloc = BlockAllocator(table)
    alloc.acquire('parent', table)
    bank = alloc.pools['kv']
    parent = alloc.page_table('parent')['kv']
    seed_rows = torch.full((page_rows, widths), 3, dtype=dtype)
    update = torch.full((page_rows, widths), 7, dtype=dtype)
    for i in range(pages):
        alloc.write('parent', 'kv', i, seed_rows)

    with Copies(bank) as fork:
        alloc.fork('parent', 'child')
    assert alloc.page_table('child')['kv'] == parent
    with Copies(bank) as first:
        target = alloc.write_one('child', 'kv', 0, update[0], 1)
    with Copies(bank) as again:
        assert alloc.write_one('child', 'kv', 0, update[0], 2) == target
    with Copies(bank) as entire:
        alloc.write_chunk('child', 'kv', page_rows, update)
    child = alloc.page_table('child')['kv']
    assert child[:2] != parent[:2] and child[2:] == parent[2:]
    assert torch.equal(bank[parent[0]], seed_rows) and torch.equal(bank[parent[1]], seed_rows)
    assert torch.equal(bank[child[0], 1:3], update[:2]) and torch.equal(bank[child[0], 3:], seed_rows[3:])
    assert torch.equal(bank[child[1]], update)
    assert all(alloc.refcount('kv', slot) == 2 for slot in parent[2:])

    dense_child = torch.empty((pages, page_rows, widths), dtype=dtype)
    with Copies(bank) as dense:
        for i, slot in enumerate(parent):
            dense_child[i].copy_(bank[slot])
    assert torch.equal(dense_child[0], seed_rows) and torch.equal(dense_child[-1], seed_rows)

    expected = ((fork, 0, 0, 0, 0), (first, page_rows * row_bytes, row_bytes, 1, 1),
                (again, 0, row_bytes, 0, 1), (entire, 0, page_rows * row_bytes, 0, 1),
                (dense, length * row_bytes, 0, pages, 0))
    for item, hist_bytes, new_bytes, hist_calls, new_calls in expected:
        assert tuple(item.record().values()) == (hist_bytes, new_bytes, hist_calls, new_calls), item.record()
    return {'prefix_rows': length, 'page_rows': page_rows, 'row_bytes': row_bytes,
            'remaining_shared_pages': len(child[2:]), 'fork_by_reference': fork.record(),
            'first_partial_write': first.record(), 'second_partial_write': again.record(),
            'aligned_full_page_write': entire.record(), 'eager_dense_snapshot_copy': dense.record(),
            'parent_unchanged': True}


def valid_run_id(value):
    if not re.fullmatch(r'[a-z0-9][a-z0-9-]{0,47}', value):
        raise argparse.ArgumentTypeError('expected a public run label with lowercase letters, digits and hyphens')
    return value


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--run-id', required=True, type=valid_run_id)
    cli.add_argument('--upstream-sha', required=True, choices=('e2a69855bb0de3663abef45b182dbc20e01dac01',))
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    assert not args.out.exists()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not torch.cuda.is_available()
    torch.set_num_threads(1)
    started = datetime.now(timezone.utc).isoformat()
    rows = [run(n) for n in (512, 2048, 8192)]
    receipt = {'source': 'independent_measurement', 'scope': 'synthetic CPU allocator mechanism only',
               'run_id': args.run_id, 'upstream_sha': args.upstream_sha, 'python': platform.python_version(),
               'torch': torch.__version__, 'architecture': platform.machine(), 'logical_cpus': os.cpu_count(),
               'dtype': 'bfloat16', 'threads': torch.get_num_threads(), 'started_utc': started,
               'finished_utc': datetime.now(timezone.utc).isoformat(), 'measurements': rows,
               'unit': 'payload bytes written by observed aten.copy_ calls, not memory-bus or storage traffic'}
    with args.out.open('x') as f:
        f.write(json.dumps(receipt, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
