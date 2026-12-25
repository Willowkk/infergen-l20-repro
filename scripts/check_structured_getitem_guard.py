#!/usr/bin/env python3
"""Exercise the published FX guard against real torch.fx Nodes on a CPU."""
import argparse
import ast
import hashlib
import json
import operator
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import torch
from torch.fx import Graph, Node

BASE = 'e2a69855bb0de3663abef45b182dbc20e01dac01'
SOURCE = 'infergen/acceleration/structured_region.py'


def extract(src):
    tree = ast.parse(src)
    fn, = [node for node in tree.body if isinstance(node, ast.FunctionDef) and
           node.name == '_unwrap_identity_node']
    env = dict(operator=operator, Node=Node, _is_noop_cast=lambda _: False)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), SOURCE, 'exec'), env)
    return env[fn.name]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('upstream', type=Path)
    cli.add_argument('patch', type=Path)
    args = cli.parse_args()
    up = args.upstream.resolve(strict=True)
    patch = args.patch.resolve(strict=True)
    sha = subprocess.check_output(['git', '-C', str(up), 'rev-parse', 'HEAD'], text=True).strip()
    if sha != BASE:
        cli.error('expected the fixed author baseline')
    original = subprocess.check_output(['git', '-C', str(up), 'show', f'{BASE}:{SOURCE}'])
    if original != (up / SOURCE).read_bytes():
        cli.error('patch input must match the fixed author baseline')
    with TemporaryDirectory(prefix='infergen-fx-guard-') as scratch:
        output = Path(scratch) / 'patched.py'
        subprocess.run(['patch', '-s', '-o', str(output), str(up / SOURCE), str(patch)], check=True)
        revised = output.read_bytes()
    old, new = map(extract, (original, revised))
    g = Graph()
    x = g.placeholder('x')
    x.meta['val'] = torch.zeros(2, 4)

    def unwrap(fn, op, args, index=0):
        out = g.call_function(op, args)
        item = g.call_function(operator.getitem, (out, index))
        return fn(item, str(item.target), item.args)

    stack = torch.ops.aten.stack.default
    try:
        unwrap(old, stack, ([x, x], 0))
    except AttributeError as exc:
        assert 'immutable_list' in str(exc) and 'meta' in str(exc)
    else:
        raise AssertionError('expected original immutable_list metadata error')
    assert unwrap(new, stack, ([x, x], 0)) is None
    split = torch.ops.aten.split_with_sizes.default
    for fn in (old, new):
        assert unwrap(fn, split, (x, [4], 1)) is x
        assert unwrap(fn, split, (x, [2, 2], 1)) is None
    print(json.dumps(dict(schema_version=1, scope='CPU FX unit test, not real-model emission',
                          upstream_sha=sha, patch_sha256=hashlib.sha256(patch.read_bytes()).hexdigest(),
                          torch=torch.__version__, original_list_error_reproduced=True,
                          patched_non_split_preserved=True, full_split_preserved=True,
                          partial_split_not_elided=True), indent=2))


if __name__ == '__main__':
    main()
