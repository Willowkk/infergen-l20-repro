#!/usr/bin/env python3
"""Archive the published Figure 8(c–d) proxy, not a same-engine ablation."""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import median

from archive_fig6_pair import BASE, HEX40, HEX64, file_sha, need

ARMS = {
    'off_hf_dynamic_cache': ('off_hf_dynamic_cache_eager', 'hf_dynamic_cache'),
    'on_infergen_vllm_eager': ('on_infergen_vllm_eager', 'infergen_vllm'),
}
ROUND = re.compile(r'^\[fig8cd\]\[([^]]+)\]\[([^]]+)\]\[bs=(1|16)\] round (\d+): ([0-9]+\.[0-9]+)s(?: \((\d+) tok\))?$')
DATA_SHA = '359778bc1ca8f1ef0374f86b7fd434e2ce77513be5788be84f0cc744fe9aaa70'


def archive(stdout, meta):
    need((meta['upstream_sha'], meta['gpu'], meta['gpus'], meta['same_worker'], meta['pod_exit_code'], meta['run_state']) in
         ((BASE, 'NVIDIA L20', 1, True, 0, 'done'), (BASE, 'NVIDIA L20', 1, True, 0, 'success')),
         'metadata must come from the verified exact terminal Run/Trial/Pod')
    model = meta['model']
    need(model in ('Qwen3-8B', 'LFM2-2.6B') and meta['input_sha256'] == DATA_SHA and
         HEX40.fullmatch(meta['model_revision']) and HEX64.fullmatch(meta['checkpoint_manifest_sha256']) and
         HEX40.fullmatch(meta['project_sha']) and re.fullmatch(r'l20-[a-z0-9-]+-fig8cd-proxy-[a-z0-9-]+',meta['run_id']),
         'unrecognized provenance or public run ID')
    versions = {key: meta['versions'][key] for key in ('python','torch','cuda_build','transformers','vllm','driver')}
    need(all(re.fullmatch(r'[a-zA-Z0-9.+_-]{1,64}', value) for value in versions.values()), 'invalid software version')
    target = (versions['python'].startswith('3.12.') and (versions['torch'], versions['cuda_build'],
              versions['transformers'], versions['vllm']) == ('2.14.0+cu130', '13.0', '5.22.2', '0.34.0'))
    need(meta['environment'] == ('target' if target else 'compatibility'), 'software stack label mismatch')
    lines = stdout.read_text(errors='strict').splitlines()
    completions = [i for i,s in enumerate(lines) if s == 'INFERGEN_JOB_EXIT=0']
    marker = 'INFERGEN_FIG8CD_RECEIPT='
    summaries = [(i,json.loads(s[len(marker):])) for i,s in enumerate(lines) if s.startswith(marker)]
    need(len(completions) == len(summaries) == 1 and summaries[0][0] < completions[0], 'missing, duplicate or out-of-order completion')
    summary_idx, summary = summaries[0]
    need(summary['model_label'] == model and summary.get('ckpt') is None, 'comparison is not the expected local checkpoint run')
    results = summary['fig8cd_kernel_ablation']
    seen = {}
    for i,s in enumerate(lines):
        m = ROUND.fullmatch(s)
        if m is None:
            continue
        label, arm, batch, number, wall, tokens = m.groups()
        need(label == model and arm in ARMS and 0 < int(number) <= 3 and i < summary_idx, 'unexpected or out-of-order timed row')
        key = arm,batch,int(number)
        need(key not in seen, 'duplicate timed row; do not mix trials')
        if arm == 'on_infergen_vllm_eager':
            need(tokens == '2048', 'vLLM did not emit all 16 × 128 measured tokens')
        else:
            need(tokens is None, 'HF token count is not directly observed by the author proxy')
        seen[key] = float(wall)
    need(len(seen) == 12, 'need four batches/arms with three log rows each')
    output = {}
    for b in ('1','16'):
        row = {}
        for arm, (author, public) in ARMS.items():
            values = [seen[arm,b,i] for i in (1,2,3)]
            ref = results[author]['bs'+b]
            need(all(math.isfinite(t) and t > 0 for t in values) and values == ref['round_latency_s'] and
                 median(values) == ref['median_latency_s'], 'summary and independently parsed log timings disagree')
            row[public] = {'round_latency_s': values, 'median_latency_s': median(values)}
        ratio = row['hf_dynamic_cache']['median_latency_s'] / row['infergen_vllm']['median_latency_s']
        need(round(ratio, 2) == results['speedup_bs'+b], 'summary proxy ratio differs from round data')
        output[b] = {**row,'proxy_speedup':ratio}
    return {'schema_version':1,'source':'independent_measurement','comparison':'cross_framework_proxy',
            **{k:meta[k] for k in ('environment','upstream_sha','model','model_revision','project_sha','checkpoint_manifest_sha256',
                                    'gpu','gpus','pod_exit_code','run_id','input_sha256','same_worker')},
            'versions':versions,'requests':16,'input_tokens_per_request':2048,'output_tokens_per_request':128,'rounds':3,
            'proof_scope':'Both arms use the author runner. HF fixed length is configured but its output count is not logged; vLLM logs 2048 output tokens per round. Cache layout, framework and scheduler differ; no same-engine ablation or token-equivalence inference.',
            'private_stdout_sha256':file_sha(stdout),'batch':output}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stdout', type=Path, help='private log-proxy or reconstructed same-Pod stdout')
    p.add_argument('metadata',type=Path,help='separately verified exact Worker/versions/terminal exit')
    p.add_argument('output',type=Path)
    a = p.parse_args()
    result = archive(a.stdout,json.loads(a.metadata.read_text()))
    with a.output.open('x') as f:
        json.dump(result,f,allow_nan=False,indent=2)
        f.write('\n')


if __name__ == '__main__':
    main()
