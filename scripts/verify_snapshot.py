#!/usr/bin/env python3
"""Verify an already-staged snapshot against its pinned manifest without network access."""
import argparse
import hashlib
import json
from pathlib import Path
import re


def verify(manifest, snapshot):
    doc = json.loads(manifest.read_text())
    rows = [(r, 'weight') for r in doc['weights']] + [(r, 'metadata') for r in doc['metadata']]
    names = {r['file'] for r, _ in rows}
    if not rows or len(names) != len(rows) or not re.fullmatch(r'[a-f0-9]{40}', doc['revision']):
        raise ValueError('invalid manifest revision or duplicate file')
    seen = []
    for row, kind in rows:
        name, expected = row['file'], row['sha256']
        if not re.fullmatch(r'[\w.-]+', name) or name.strip('.') == '' or not re.fullmatch(r'[a-f0-9]{64}', expected):
            raise ValueError('invalid manifest filename or hash')
        f = snapshot / name
        if not f.is_file() or f.is_symlink():
            raise ValueError(f'missing or non-regular file: {name}')
        size = f.stat().st_size
        if 'bytes' in row and row['bytes'] != size:
            raise ValueError(f'incorrect length: {name}')
        with f.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                raise ValueError(f'incorrect SHA-256: {name}')
        seen.append({'file': name, 'kind': kind, 'bytes': size, 'sha256': expected})
    index = snapshot / 'model.safetensors.index.json'
    if index.is_file():
        if index.name not in names:
            raise ValueError('checkpoint index is not pinned')
        weights = {r['file'] for r, k in rows if k == 'weight'}
        referenced = set(json.loads(index.read_text())['weight_map'].values())
        if not weights or referenced != weights:
            raise ValueError('index refers to a different set of weight shards')
    extras = sorted(x.name for x in snapshot.glob('*.safetensors') if x.name not in names)
    if extras:
        raise ValueError('snapshot contains unpinned safetensors files')
    return {'model': doc['model'], 'revision': doc['revision'], 'files_verified': len(seen),
            'weight_bytes': sum(x['bytes'] for x in seen if x['kind'] == 'weight'), 'files': seen}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest', type=Path)
    p.add_argument('snapshot', type=Path)
    args = p.parse_args()
    print(json.dumps(verify(args.manifest, args.snapshot), allow_nan=False))


if __name__ == '__main__':
    main()
