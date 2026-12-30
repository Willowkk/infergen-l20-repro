#!/usr/bin/env python3
"""Run the fixed author's Figure 6 tokenizer protocol without loading model weights."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys

from archive_fig6_pair import BASE, MODELS, WORKLOADS, file_sha, need

DATA_HASHES = {
    'sharegpt': '1a5074614b4ca53ab88a32ee26fe851de59e02ff1ad699b3d24a22057487bf76',
    'humaneval': '139c8f52892ef7f67eb4da72fccca4cbd960c8a5e270fdfbbdd896d880c45b62',
    'govreport': '359778bc1ca8f1ef0374f86b7fd434e2ce77513be5788be84f0cc744fe9aaa70',
}
AUTHOR_HELPER_SHA256 = '48ca2958e2c82e8110869a12f351cc36ed0f1e3cda3284399d3da6824b1446d4'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('upstream', type=Path)
    p.add_argument('datasets', type=Path)
    p.add_argument('tokenizer_root', type=Path)
    p.add_argument('project_configs', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    helper = a.upstream / 'paper-repro/scripts/vllm_helper.py'
    need(file_sha(helper) == AUTHOR_HELPER_SHA256, 'author helper does not match the pinned revision')
    os.environ.update(INFERGEN_DATASETS_DIR=str(a.datasets.resolve()), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    sys.path.insert(0, str(helper.parent))
    from vllm_helper import load_workload_prompts
    from transformers import AutoTokenizer, __version__ as transformers_version

    for workload, sha in DATA_HASHES.items():
        need(file_sha(a.datasets / f'{workload}.json') == sha, f'{workload} input hash mismatch')
    rows = []
    for label in MODELS:
        context = 4096 if label == 'Zamba2-2.7B' else 16384
        slug = label.lower()
        manifest = a.project_configs / f'{slug}-snapshot.json'
        x = json.loads(manifest.read_text())
        directory = a.tokenizer_root / slug
        for rec in x['metadata']:
            path = directory / rec['file']
            need(('bytes' not in rec or path.stat().st_size == rec['bytes']) and file_sha(path) == rec['sha256'],
                 f'{label} metadata hash mismatch: {path.name}')
        tok = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        for workload, (n, cap) in WORKLOADS.items():
            prompts, max_out = load_workload_prompts(workload, tok, max_model_len=context)
            need(len(prompts) == n and max_out == cap, f'{label} {workload}: workload count or output cap mismatch')
            bound = context - cap - 1
            lens = list(map(len, prompts))
            need(min(lens) > 0 and max(lens) <= bound, f'{label} {workload}: token length out of range')
            rows.append({'model': label, 'revision': x['revision'], 'manifest_sha256': file_sha(manifest),
                         'workload': workload, 'requests': n, 'output_cap': cap, 'context': context,
                         'input_tokens': sum(lens), 'min_input_tokens': min(lens), 'max_input_tokens': max(lens),
                         'at_input_limit': sum(l == bound for l in lens),
                         'prompt_token_sha256': hashlib.sha256(json.dumps(prompts, separators=(',', ':')).encode()).hexdigest()})
    with a.output.open('x') as f:
        json.dump({'schema_version': 1, 'source': 'independent_cpu_input_audit', 'upstream_sha': BASE,
                   'author_helper_sha256': file_sha(helper), 'dataset_sha256': DATA_HASHES, 'transformers': transformers_version,
                   'python': platform.python_version(), 'cpu_arch': platform.machine(),
                   'scope': 'Tokenizer only, no weights or GPU time. Inputs at the limit may have been truncated or naturally exact length.',
                   'points': rows}, f, indent=2)
        f.write('\n')


if __name__ == '__main__':
    main()
