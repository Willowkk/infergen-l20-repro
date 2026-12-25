#!/usr/bin/env python3
"""Export one clean same-worker Figure 10 comparison without token sequences or logs."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median

BASE = 'e2a69855bb0de3663abef45b182dbc20e01dac01'
ARMS = ('shared_kv', 'independent_kv', 'native_vllm')
KEYS = ('num_gpu_blocks', 'attention_modules_observed', 'sharing_targets_observed',
        'kv_banks_from_attention_targets', 'prompt_token_sha256', 'warmup_requests',
        'round_out_tokens', 'round_tok_s', 'round_wall_s', 'median_tok_s', 'gpu_kv_cache_tokens',
        'max_concurrency_for_tokens', 'max_concurrency_x')


def extract(raw, budget, run_id, exit_code):
    if exit_code != 0 or not re.fullmatch(r'l20-fig10ab-[a-z0-9-]+', run_id):
        raise ValueError('expected verified clean exit and public run label')
    lines = raw.decode(errors='replace').splitlines()
    summaries = [json.loads(line.split('=', 1)[1]) for line in lines if line.startswith('INFERGEN_FIG10AB_SUMMARY=')]
    records = [json.loads(line.split('=', 1)[1]) for line in lines if line.startswith('INFERGEN_FIG10AB_ARM=')]
    if len(summaries) != 1:
        raise ValueError('missing unique comparison summary')
    budget_rows = summaries[0]['budgets'][f'{budget}MiB']
    if len([x for x in records if x['kv_mib'] == budget]) != 3:
        raise ValueError('expected exactly three arms for this budget')
    result = {}
    for arm in ARMS:
        observed, = [x for x in records if x['label'] == arm and x['kv_mib'] == budget]
        if budget_rows[arm] != observed or observed.get('error'):
            raise ValueError(f'summary and independent arm disagree for {arm}')
        row = {k: observed[k] for k in KEYS if k in observed}
        if row['round_out_tokens'] != [4096]*3 or row['warmup_requests'] != 2:
            raise ValueError('invalid warmup or output counts')
        if any(len(row[k]) != 3 or any(not math.isfinite(x) or x <= 0 for x in row[k])
               for k in ('round_tok_s', 'round_wall_s')):
            raise ValueError('invalid timing rounds')
        if abs(median(row['round_tok_s']) - row['median_tok_s']) > .00501:
            raise ValueError('invalid median')
        n, shared, banks = (row[k] for k in ('attention_modules_observed','sharing_targets_observed','kv_banks_from_attention_targets'))
        if any(type(x) is not int for x in (n, shared, banks)) or not 0 <= shared < n or banks != n-shared:
            raise ValueError('invalid KV sharing counters')
        if (arm == 'independent_kv' and shared != 0) or (arm == 'shared_kv' and shared <= 0):
            raise ValueError('sharing toggle did not take effect')
        result[arm] = row
    digests = {x['prompt_token_sha256'] for x in result.values()}
    if len(digests) != 1 or not re.fullmatch(r'[0-9a-f]{64}', next(iter(digests))):
        raise ValueError('the three prompt sets do not match')
    correctness = {}
    for other, suffix in (('independent_kv', 'indep'), ('native_vllm', 'native')):
        first = budget_rows[f'shared_vs_{suffix}_first_tok_match']
        exact = budget_rows[f'shared_vs_{other}_exact_match']
        if not all(re.fullmatch(r'(?:[0-9]|[12][0-9]|3[0-2])/32', x) for x in (first, exact)):
            raise ValueError('invalid output evidence')
        correctness[other] = {'first_token_matches': int(first.split('/')[0]), 'exact_sequences': int(exact.split('/')[0])}
    return dict(schema_version=1, source='independent_measurement', upstream_sha=BASE, run_id=run_id,
                model='Gemma3n-E2B', gpu='NVIDIA L20', gpus=1, pod_exit_code=0, same_worker=True, budget_mib=budget,
                input_requests=32, input_tokens_per_request=2048, output_tokens_per_request=128,
                arms=result, correctness=correctness,
                shared_vs_independent_tok_s=result['shared_kv']['median_tok_s']/result['independent_kv']['median_tok_s'],
                private_stdout_sha256=hashlib.sha256(raw).hexdigest(),
                limits='Sharing targets are runtime model metadata, not pointer identity. Capacity and maximum concurrency are engine estimates, not observed peak concurrency or physical I/O.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('log', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--run-id', required=True)
    p.add_argument('--pod-exit', type=int, required=True)
    p.add_argument('--budget-mib', type=int, required=True, choices=(256, 1024))
    a = p.parse_args()
    data = extract(a.log.read_bytes(), a.budget_mib, a.run_id, a.pod_exit)
    with a.output.open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
