#!/usr/bin/env python3
"""Rebuild upstream prompt subsets from independently verified original files."""
import argparse
import hashlib
import json
from pathlib import Path

SOURCES = {
    'sharegpt': ('192ab2185289094fc556ec8ce5ce1e8e587154ca', '35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4'),
    'humaneval': ('7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544', '2f2871a15fbc95b6c683043359f4ed8e144c5a1c4f24f25f66bc51f598dfcfb6'),
    'govreport': ('4e21184e01ae8017e2c036e180fe5e541fef60a0', 'd4f4fa6f96f2cb43ffcdbf5e1d39d2ce1ebff5314d0a92413211103aae3d5957'),
}


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in [*SOURCES, 'output']:
        cli.add_argument(name, type=Path)
    a = cli.parse_args()
    import ijson
    import pyarrow.parquet as pq
    for name, (_, digest) in SOURCES.items():
        assert sha(getattr(a, name)) == digest, name
    a.output.mkdir()
    with a.sharegpt.open('rb') as src:
        prompts, sessions = [], []
        for row in ijson.items(src, 'item'):
            turn = row.get('conversations') or []
            if not turn:
                continue
            first = (turn[0].get('value') or '').strip()
            if len(prompts) < 512 and len(first) >= 16:
                prompts.append(first)
            if len(sessions) < 64 and len(turn) >= 6:
                six = [(x.get('value') or '').strip() for x in turn[:6]]
                if all(len(x) >= 8 for x in six):
                    sessions.append(six)
            if len(prompts) == 512 and len(sessions) == 64:
                break
    humaneval = pq.read_table(a.humaneval, columns=['prompt'])['prompt'].to_pylist()
    docs = pq.read_table(a.govreport, columns=['report'])['report'].to_pylist()
    govreport = [x for x in docs if x and len(x) >= 1000][:128]
    assert (len(prompts), len(sessions), len(humaneval), len(govreport)) == (512, 64, 164, 128)
    payload = {'sharegpt': {'prompts': prompts, 'sessions_3turn': sessions},
               'humaneval': humaneval, 'govreport': govreport}
    receipt = {}
    for name, val in payload.items():
        f = a.output / f'{name}.json'
        f.write_text(json.dumps(val, ensure_ascii=False, indent=2 if name == 'humaneval' else None) + '\n', encoding='utf-8')
        rev, h = SOURCES[name]
        receipt[name] = {'upstream_revision': rev, 'original_sha256': h, 'normalized_sha256': sha(f),
                         'count': len(val['prompts']) if name == 'sharegpt' else len(val)}
    receipt['sharegpt']['three_turn_sessions'] = len(sessions)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
