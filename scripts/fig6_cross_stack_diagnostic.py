#!/usr/bin/env python3
"""Cross-check first measured Figure 6 outputs across stacks, not throughput."""
import argparse
import json
from pathlib import Path

from archive_fig6_pair import BASE, WORKLOADS, file_sha, need
from fig6_divergence import summarize


def load(pair_path, arms, environment):
    pair = json.loads(pair_path.read_text())
    need((pair['source'], pair['upstream_sha'], pair['environment'], pair['pod_exit_code'], pair['same_worker_verified']) ==
         ('independent_measurement', BASE, environment, 0, True), 'requires an accepted same-worker pair')
    workload = pair['workload']
    tokens = {}
    for arm in ('native', 'infergen'):
        path = arms / f'{arm}_toks.json'
        need(file_sha(path) == pair['private_evidence_sha256'][path.stem], f'{arm} token file hash mismatch')
        tokens[arm] = json.loads(path.read_text())[workload]
    summary = summarize(tokens['native'], tokens['infergen'], workload)
    for field in ('requests', 'first_token_matches', 'exact_sequence_matches', 'token_round'):
        need(summary[field] == pair['greedy_agreement'][field], f'accepted-pair count mismatch: {field}')
    need(abs(summary['mean_prefix_match_ratio'] - pair['greedy_agreement']['mean_prefix_match_ratio']) <= 1e-6,
         'accepted-pair prefix ratio mismatch')
    return pair, tokens


def compare(target_path, target_arms, compat_path, compat_arms):
    target, t = load(target_path, target_arms, 'target')
    compat, c = load(compat_path, compat_arms, 'compatibility')
    for field in ('model', 'model_revision', 'workload', 'workload_sha256', 'checkpoint_manifest_sha256', 'gpu', 'gpus', 'configuration'):
        need(target[field] == compat[field], f'not comparable: {field}')
    workload = target['workload']
    need(not target['infergen_vllm']['required_unused_checkpoint_keys_count'] and
         not compat['infergen_vllm']['required_unused_checkpoint_keys_count'], 'asymmetric checkpoint exclusions')
    inputs = {p[a]['prompt_token_sha256'] for p in (target, compat) for a in ('native_vllm', 'infergen_vllm')}
    need(len(inputs) == 1, 'cross-stack input token mismatch')
    n = WORKLOADS[workload][0]
    counts = {'exact_in_both_stacks': 0, 'exact_in_target_only': 0, 'exact_in_compatibility_only': 0, 'exact_in_neither_stack': 0}
    for a, b, x, y in zip(t['native'], t['infergen'], c['native'], c['infergen']):
        key = {(True, True): 'exact_in_both_stacks', (True, False): 'exact_in_target_only',
               (False, True): 'exact_in_compatibility_only', (False, False): 'exact_in_neither_stack'}[a == b, x == y]
        counts[key] += 1
    need(sum(counts.values()) == n, 'request partition mismatch')
    return {'model': target['model'], 'workload': workload, 'requests': n, 'prompt_token_sha256': next(iter(inputs)),
            'pairs': {p['environment']: {'run_id': p['run_id'], 'sha256': file_sha(path)}
                      for p, path in ((target, target_path), (compat, compat_path))},
            'same_arm_across_stacks': {a: summarize(c[a], t[a], workload) for a in ('native', 'infergen')},
            'within_stack_agreement_by_request': counts}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pair', action='append', nargs=4, required=True, type=Path,
                   metavar=('TARGET_RECEIPT', 'TARGET_ARMS', 'COMPAT_RECEIPT', 'COMPAT_ARMS'))
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    rows = [compare(*paths) for paths in args.pair]
    need(len({(r['model'], r['workload']) for r in rows}) == len(rows), 'duplicate diagnostic point')
    result = {'schema_version': 1, 'source': 'derived_from_independent_greedy_outputs', 'upstream_sha': BASE,
              'scope': 'First timed round, same inputs and fixed weights. Cross-stack outputs are not same-worker repeats; software and physical worker effects are not isolated. No throughput ratio, accuracy or causal inference. Length labels from summarize use compatibility as reference.',
              'points': sorted(rows, key=lambda r: (r['model'], r['workload']))}
    with args.output.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
