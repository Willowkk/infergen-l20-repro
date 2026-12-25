#!/usr/bin/env python3
"""Exercise shape methods extracted from the two hash-pinned vLLM sources.

Pass an isolated InferGen tree with vllm-short-conv-shape-abi.patch applied.
This CPU test validates only shape/API behavior, not a GPU operator or a model.
"""
import argparse
import ast
import hashlib
import inspect
import json
from pathlib import Path

HASHES = ('9aa40a17f77b29915b6df5098b8efc62f1a16511d5ca80d06ea5f2cbb8fde71a',
          'c117c618fa331d6299ea07839b2f3aec8c295b143488e997547528b7be51e740')


def named(items, name):
    return next(item for item in items if getattr(item, 'name', None) == name)


def divide(x, y):
    if x % y:
        raise ValueError('nonintegral tensor parallel partition')
    return x // y


def extracted_calculator(path, digest, dim_first):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError('vLLM source hash mismatch')
    source = ast.parse(content)
    raw = named(source.body, 'MambaStateShapeCalculator')
    raw.body = [named(raw.body, name) for name in ('_orient_conv_shape', 'short_conv_state_shape')]
    ns = {'divide': divide, 'is_conv_state_dim_first': lambda: dim_first}
    exec(compile(ast.Module([raw], []), str(path), 'exec'), ns)
    return ns['MambaStateShapeCalculator'].short_conv_state_shape


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('patched_upstream', type=Path)
    p.add_argument('vllm_legacy_source', type=Path)
    p.add_argument('vllm_target_source', type=Path)
    a = p.parse_args()
    src = a.patched_upstream / 'infergen/backends/vllm'
    trees = [ast.parse((src / name).read_bytes()) for name in ('short_conv_ops.py', 'model.py')]
    for tree in trees:
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                 and n.func.id == 'short_conv_state_shape_compat']
        if len(calls) != 1:
            raise ValueError('expected precisely one adapted call in each file')
    ns = {}
    exec(compile(ast.Module([named(trees[0].body, 'short_conv_state_shape_compat')], []), 'adapter', 'exec'), ns)
    adapter = ns['short_conv_state_shape_compat']
    count = 0
    for ds in (False, True):
        old = extracted_calculator(a.vllm_legacy_source, HASHES[0], ds)
        new = extracted_calculator(a.vllm_target_source, HASHES[1], ds)
        assert 'num_spec' not in inspect.signature(old).parameters
        assert 'num_spec' in inspect.signature(new).parameters
        for tp in (1, 2, 4):
            for width in (3, 4, 6):
                kw = dict(tp_world_size=tp, intermediate_size=2048, conv_kernel=width)
                ns['_short_conv_shape_calculator'] = lambda: (old, False)
                assert adapter(**kw, num_spec=0) == old(**kw) == new(**kw, num_spec=0)
                try:
                    adapter(**kw, num_spec=3)
                except NotImplementedError:
                    pass
                else:
                    raise AssertionError('old API accepted unsupported speculative length')
                ns['_short_conv_shape_calculator'] = lambda: (new, True)
                assert adapter(**kw, num_spec=0) == old(**kw)
                assert adapter(**kw, num_spec=3) == new(**kw, num_spec=3)
                count += 4
    print(json.dumps({'checks_passed': count, 'call_sites_checked': 2, 'layouts': ['SD', 'DS'],
                      'tp_values': [1, 2, 4], 'conv_widths': [3, 4, 6], 'scope': 'CPU shape/API only'}))


if __name__ == '__main__':
    main()
