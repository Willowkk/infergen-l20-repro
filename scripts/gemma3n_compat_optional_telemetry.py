#!/usr/bin/env python3
"""Disable only the unused W&B training logger in a private timm 1.0.32 overlay.

The normal vLLM model registration uses sitecustomize in fresh workers, so this
adaptation does not install a competing site hook. Do not apply to a shared
environment. The original wheel remains unchanged and the source hash is pinned.
"""
import argparse
import hashlib
from pathlib import Path

SOURCE_SHA = '273b0fccdcbad0020685141e81e643a7325a4ab02589b221885e233c513519ff'
OPTIONAL_IMPORT = b'try: \n    import wandb\nexcept ImportError:\n    pass\n'
NO_TELEMETRY = b'# The isolated inference job does not run W&B training telemetry.\n'
LOG_CALL = b'        wandb.log(rowd)\n'


def adapt(source):
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA or source.count(OPTIONAL_IMPORT) != 1 or source.count(LOG_CALL) != 1:
        raise ValueError('unexpected timm optional logger source')
    return source.replace(OPTIONAL_IMPORT, NO_TELEMETRY).replace(
        LOG_CALL, b'        raise RuntimeError("W&B training telemetry is disabled in this inference overlay")\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('overlay', type=Path)
    a = p.parse_args()
    target = a.overlay / 'timm/utils/summary.py'
    if not target.is_file() or target.is_symlink() or not target.resolve().is_relative_to(a.overlay.resolve(strict=True)):
        raise ValueError('expected a regular logger module in the job-local overlay')
    patched = adapt(target.read_bytes())
    compile(patched, str(target), 'exec')
    target.write_bytes(patched)
    print('INFERGEN_TIMM_LOGGER_SHA256=' + hashlib.sha256(patched).hexdigest())


if __name__ == '__main__':
    main()
