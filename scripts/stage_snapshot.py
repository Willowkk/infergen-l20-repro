#!/usr/bin/env python3
"""Resume downloading a public, SHA-256-pinned model snapshot; never publish the model files."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import os
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import quote


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def lock_destination(directory):
    lock = directory / '.snapshot-writer.lock'
    fd = os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        os.close(fd)
        raise
    return fd


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('manifest', type=Path)
    cli.add_argument('destination', type=Path)
    cli.add_argument('--source', choices=('huggingface', 'modelscope'), default='huggingface')
    cli.add_argument('--jobs', type=int, choices=range(1, 5), default=2)
    cli.add_argument('--max-attempts', type=int, choices=range(1, 9), default=6)
    cli.add_argument('--transfer-timeout-s', type=int, default=120,
                     help='Total time budget for each curl attempt (default: 120 seconds)')
    a = cli.parse_args()
    if not 20 <= a.transfer_timeout_s <= 1800:
        cli.error('--transfer-timeout-s must be between 20 and 1800')
    doc = json.loads(a.manifest.read_text())
    model, rev = doc['model'], doc['revision']
    assert re.fullmatch(r'[\w.-]+/[\w.-]+', model) and re.fullmatch(r'[0-9a-f]{40}', rev)
    rows = doc['weights'] + doc['metadata']
    assert rows and len(rows) == len({r['file'] for r in rows})
    for r in rows:
        assert re.fullmatch(r'[\w.-]+', r['file']) and r['file'] not in ('.', '..')
        assert re.fullmatch(r'[0-9a-f]{64}', r['sha256'])
    a.destination.mkdir(exist_ok=True)
    if a.destination.is_symlink() or not a.destination.is_dir():
        cli.error('destination must be a real directory')
    try:
        _lock_fd = lock_destination(a.destination)
    except BlockingIOError:
        cli.error('another snapshot writer holds this destination')
    # Keep the lock for the lifetime of the process; never unlink the lock file.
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
            status = subprocess.run(['curl', '-fLsS', '-C', '-', '--connect-timeout', '15',
                                     '--max-time', str(a.transfer_timeout_s),
                                     '-o', str(part), f'{base}/{quote(f.name)}?download=true&resume_at={offset}'],
                                    pass_fds=(_lock_fd,)).returncode
            if status == 0 or (r.get('bytes') is not None and part.exists() and part.stat().st_size == r['bytes']):
                break
        if not good(part):
            raise RuntimeError(f'{f.name}: incomplete or failed checksum; .part retained')
        part.rename(f)
        print(f'{f.name}: verified {f.stat().st_size} bytes', flush=True)

    failures = []
    count = 0
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        pending = {pool.submit(get, row): row['file'] for row in rows}
        for future in as_completed(pending):
            try:
                future.result()
                count += 1
            except (OSError, RuntimeError) as exc:
                failures.append(pending[future])
                print(f'{pending[future]}: {exc}', flush=True)
    print(json.dumps({'model': model, 'revision': rev, 'files_verified': count, 'files_total': len(rows),
                      'incomplete': sorted(failures), 'source': a.source}), flush=True)
    raise SystemExit(bool(failures))


if __name__ == '__main__':
    main()
