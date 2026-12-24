#!/usr/bin/env python3
"""Resume downloading a public, SHA-256-pinned model snapshot; never publish the model files."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import quote


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('manifest', type=Path)
    cli.add_argument('destination', type=Path)
    cli.add_argument('--source', choices=('huggingface', 'modelscope'), default='huggingface')
    cli.add_argument('--jobs', type=int, choices=range(1, 5), default=2)
    cli.add_argument('--max-attempts', type=int, choices=range(1, 9), default=6)
    a = cli.parse_args()
    doc = json.loads(a.manifest.read_text())
    model, rev = doc['model'], doc['revision']
    assert re.fullmatch(r'[\w.-]+/[\w.-]+', model) and re.fullmatch(r'[0-9a-f]{40}', rev)
    rows = doc['weights'] + doc['metadata']
    assert rows and len(rows) == len({r['file'] for r in rows})
    for r in rows:
        assert re.fullmatch(r'[\w.-]+', r['file']) and r['file'] not in ('.', '..')
        assert re.fullmatch(r'[0-9a-f]{64}', r['sha256'])
    a.destination.mkdir(exist_ok=True)
    base = (f'https://huggingface.co/{model}/resolve/{rev}' if a.source == 'huggingface'
            else f'https://modelscope.cn/models/{model}/resolve/master')

    def get(r):
        f = a.destination / r['file']
        part = f.with_name(f.name + '.part')
        assert not f.is_symlink() and not part.is_symlink()
        def good(path):
            return path.is_file() and (r.get('bytes') is None or path.stat().st_size == r['bytes']) and sha(path) == r['sha256']
        if f.exists():
            if not good(f):
                raise RuntimeError(f'Existing file failed verification: {f.name}')
            print(f'{f.name}: already verified', flush=True)
            return
        for attempt in range(a.max_attempts):
            offset = part.stat().st_size if part.exists() else 0
            if r.get('bytes') is not None and offset >= r['bytes']:
                break
            status = subprocess.run(['curl', '-fLsS', '-C', '-', '--connect-timeout', '15', '--max-time', '120',
                                     '-o', str(part), f'{base}/{quote(f.name)}?download=true&resume_at={offset}']).returncode
            if status == 0 or (r.get('bytes') is not None and part.exists() and part.stat().st_size == r['bytes']):
                break
        if not good(part):
            raise RuntimeError(f'{f.name}: incomplete or failed checksum; .part retained')
        part.rename(f)
        print(f'{f.name}: verified {f.stat().st_size} bytes', flush=True)

    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        completed = list(pool.map(get, rows))
    print(json.dumps({'model': model, 'revision': rev, 'files_verified': len(completed), 'source': a.source}), flush=True)


if __name__ == '__main__':
    main()
