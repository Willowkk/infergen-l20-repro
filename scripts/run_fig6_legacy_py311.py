#!/usr/bin/env python3
"""Compatibility-only Figure 6 entrypoint; never treat results as target-stack data.

Invoke as a file with UPSTREAM/paper-repro/scripts/bench_fig6_vllm.py as the first
argument. Emission happens in this process. Upstream launches each serving arm
in a separate process using its original worker script. No site hook is added.
"""
import dataclasses
import functools
import runpy
import sys
from pathlib import Path


def main():
    if len(sys.argv) < 2 or sys.version_info[:2] != (3, 11):
        raise SystemExit('usage on Python 3.11: run_fig6_legacy_py311.py UPSTREAM/paper-repro/scripts/bench_fig6_vllm.py [args]')
    file = Path(sys.argv[1]).resolve(strict=True)
    if file.name != 'bench_fig6_vllm.py':
        raise SystemExit('expected the upstream Figure 6 script')
    original = dataclasses.make_dataclass

    @functools.wraps(original)
    def make_dataclass(*args, module=None, **kwargs):
        item = original(*args, **kwargs)
        if module is not None:
            item.__module__ = module
        return item

    dataclasses.make_dataclass = make_dataclass
    sys.argv = [str(file), *sys.argv[2:]]
    runpy.run_path(str(file), run_name='__main__')


if __name__ == '__main__':
    main()
