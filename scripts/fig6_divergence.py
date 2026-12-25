#!/usr/bin/env python3
"""Explain where Figure 6 greedy outputs diverge without publishing token IDs."""
import argparse
import json
from pathlib import Path
from statistics import median

from archive_fig6_pair import WORKLOADS, agreement, file_sha, need


def summarize(native, generated, workload):
    n, cap = WORKLOADS[workload]
    counts = agreement(native, generated, n, cap)
    strict_prefix = overlap_diff = shorter = longer = equal = both_cap = 0
    prefix_at_overlap_diff = []
    for a, b in zip(native, generated):
        shorter += len(b) < len(a)
        longer += len(b) > len(a)
        equal += len(b) == len(a)
        both_cap += len(b) == len(a) == cap
        match = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        if match is not None:
            overlap_diff += 1
            prefix_at_overlap_diff.append(match)
        elif a != b:
            strict_prefix += 1
    need(counts['exact_sequence_matches'] + overlap_diff + strict_prefix == n, 'partition mismatch')
    return dict(counts, overlapping_token_divergences=overlap_diff,
                strict_prefix_only_differences=strict_prefix,
                generated_output_shorter=shorter, generated_output_longer=longer,
                same_output_length=equal, both_reach_output_cap=both_cap,
                overlap_divergence_prefix_tokens_median=median(prefix_at_overlap_diff) if overlap_diff else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('accepted_pair', type=Path)
    p.add_argument('private_arms_directory', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    pair = json.loads(a.accepted_pair.read_text())
    need(pair['source'] == 'independent_measurement' and pair['pod_exit_code'] == 0 and pair['same_worker_verified'],
         'input must be a previously accepted same-worker pair')
    w = pair['workload']
    paths = [a.private_arms_directory / f'{key}.json' for key in ('native_toks', 'infergen_toks')]
    for path in paths:
        need(file_sha(path) == pair['private_evidence_sha256'][path.stem], 'token input hash differs from the accepted pair')
    a_tokens, b_tokens = (json.loads(x.read_text())[w] for x in paths)
    out = summarize(a_tokens, b_tokens, w)
    for key in ('requests', 'first_token_matches', 'exact_sequence_matches', 'token_round'):
        need(out[key] == pair['greedy_agreement'][key], 'agreement count differs from the accepted pair')
    need(abs(out['mean_prefix_match_ratio'] - pair['greedy_agreement']['mean_prefix_match_ratio']) <= 0.000001,
         'prefix agreement differs from accepted pair')
    result = dict(schema_version=1, source='derived_from_independent_greedy_outputs',
                  environment=pair['environment'], model=pair['model'], workload=w,
                  pair_run_id=pair['run_id'], accepted_pair_sha256=file_sha(a.accepted_pair),
                  note='First timed round only. Shorter output does not, by itself, identify EOS or the cause of divergence.', counts=out)
    with a.output.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
