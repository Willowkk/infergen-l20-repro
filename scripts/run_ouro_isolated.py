#!/usr/bin/env python3
"""Run untouched timed blocks of the pinned Figure 7 Ouro script in isolation."""
import argparse
import hashlib
from pathlib import Path
import sys

PIN = '91ad8175cf41414e2c3a708eacd42f013fd4ddbf87d27f43cd07067a832d74af'


def isolate(source, mode):
    if hashlib.sha256(source).hexdigest() != PIN or mode not in ('generated', 'handwritten'):
        raise ValueError('unexpected Ouro source or isolation mode')
    text = source.decode()
    serial = '    # System 1 & 2: skip if --only-infergen\n'
    generated = '    # System 4 FIRST (before parent touches CUDA, so vLLM subprocess gets 100% clean GPU!)\n'
    finish = '    out_path.parent.mkdir(parents=True, exist_ok=True)\n'
    for token in (serial, generated, finish):
        if text.count(token) != 1:
            raise ValueError('unexpected Ouro boundary')
    a, b, c = (text.index(mark) for mark in (serial, generated, finish))
    if not a < b < c:
        raise ValueError('unexpected order')
    if mode == 'generated':
        # Keep the direct-emission probe: its result determines the subsequent vLLM export route.
        return text[:a] + text[b:]
    return text[:b] + text[c:]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('mode', choices=('generated', 'handwritten'))
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    src, ckpt = a.source.resolve(strict=True), a.checkpoint.resolve(strict=True)
    if a.output.exists():
        p.error('use a fresh output file')
    args = [str(src), '--model-label', 'Ouro-2.6B', '--ckpt', str(ckpt), '--rounds', '3', '--out-json', str(a.output.resolve())]
    if a.mode == 'handwritten':
        args.append('--skip-recompute')
    body = isolate(src.read_bytes(), a.mode)
    print('INFERGEN_OURO_ISOLATED=' + a.mode, flush=True)
    sys.argv[:] = args
    exec(compile(body, str(src), 'exec'), {'__name__':'__main__', '__file__':str(src)})


if __name__ == '__main__':
    main()
