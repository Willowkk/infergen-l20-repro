#!/usr/bin/env python3
"""Validate one Figure 6 pair and export only allowlisted aggregate evidence.

Use only for an observed run with a successful generated-model gate and exit status.
The private metadata must refer to the same run as both worker files and token IDs.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median

BASE = 'e2a69855bb0de3663abef45b182dbc20e01dac01'
MODELS = ('Qwen3-8B', 'Qwen3-30B-A3B', 'Qwen3.5-4B', 'Zamba2-2.7B', 'LFM2-2.6B', 'Gemma3n-E2B')
WORKLOADS = {'sharegpt': (256, 512), 'humaneval': (164, 256), 'govreport': (64, 256)}
ARMS = ('native_vllm', 'infergen_vllm')
HEX40 = re.compile(r'[0-9a-f]{40}')
HEX64 = re.compile(r'[0-9a-f]{64}')
LABEL = re.compile(r'[A-Za-z0-9_.+-]{1,100}')


def need(condition, message):
    if not condition:
        raise ValueError(message)


def valid_label(x):
    return isinstance(x, str) and LABEL.fullmatch(x)


def measurement(arm, n, max_out):
    need(arm['num_prompts'] == n and arm['max_out'] == max_out, 'unexpected workload shape')
    t, c, rates = (arm[k] for k in ('round_wall_s', 'round_out_tokens', 'round_tok_s'))
    need(len(t) == len(c) == len(rates) >= 3, 'need three timed rounds in each arm')
    need(all(type(v) is int and n <= v <= n * max_out for v in c), 'invalid output-token count')
    need(all(math.isfinite(v) and v > 0 for v in (*t, *rates)), 'invalid timing or throughput')
    # Upstream retains wall time to 4 decimals and rates to 2 decimals.
    for sec, tokens, rate in zip(t, c, rates):
        need(tokens / (sec + .000051) - .0051 <= rate <= tokens / max(sec - .000051, 1e-12) + .0051,
             'throughput does not match worker timing and token count')
    need(abs(arm['median_tok_s'] - median(rates)) <= .0051, 'worker median does not match rounds')
    need(arm['prefix_reset_acknowledged'] == len(t) + 1, 'missing acknowledged cache reset')
    need(HEX64.fullmatch(arm['prompt_token_sha256']), 'invalid token digest')
    need(type(arm['input_tokens']) is int and arm['input_tokens'] >= n, 'invalid input-token count')
    return {k: arm[k] for k in ('num_prompts','max_out','round_wall_s','round_out_tokens','round_tok_s',
                                  'median_tok_s','prefix_reset_acknowledged','prompt_token_sha256','input_tokens')}


def agreement(a, b, n, max_out):
    need(len(a) == len(b) == n, 'tokens must cover every request in both arms')
    first = exact = 0
    prefixes = []
    for left, right in zip(a, b):
        for seq in (left, right):
            need(isinstance(seq, list) and 0 < len(seq) <= max_out and
                 all(type(tok) is int and tok >= 0 for tok in seq), 'empty or malformed output sequence')
        first += left[0] == right[0]
        exact += left == right
        good = 0
        for x, y in zip(left, right):
            if x != y:
                break
            good += 1
        prefixes.append(good / max(len(left), len(right)))
    return {'requests': n, 'first_token_matches': first, 'exact_sequence_matches': exact,
            'mean_prefix_match_ratio': sum(prefixes) / n, 'token_round': 1}


def capture(summary, workers, tokens, meta, workload):
    model = summary['model_label']
    need(model in MODELS, 'unexpected model')
    n, max_out = WORKLOADS[workload]
    tp = 4 if model == 'Qwen3-30B-A3B' else 1
    need(meta['upstream_sha'] == BASE and summary['tp'] == tp and meta['gpus'] == tp and meta['gpu'] == 'NVIDIA L20',
         'incorrect baseline or GPU allocation')
    need(meta['same_worker_verified'] is True and meta['pod_exit_code'] == 0 and
         meta['generated_smoke_tokens'] >= 1, 'missing worker, exit, or generated-model acceptance')
    need(HEX40.fullmatch(meta['project_sha']) and HEX40.fullmatch(meta['model_revision']) and
         HEX64.fullmatch(meta['workload_sha256']) and HEX64.fullmatch(meta['checkpoint_manifest_sha256']),
         'missing version or data hashes')
    prefix = 'l20-fig11ab-' if meta.get('figure11_l20_kv_budget_bytes') is not None else 'l20-fig6-'
    need(valid_label(meta['run_id']) and meta['run_id'].startswith(prefix), 'use a public experiment ID for the correct protocol')
    versions = {key: meta['versions'][key] for key in ('python','torch','cuda_build','transformers','vllm','driver')}
    need(all(valid_label(v) for v in versions.values()), 'invalid version field')
    scope = meta['environment']
    need(scope in ('target','compatibility'), 'classify the real software environment')
    target = versions['python'].startswith('3.12.') and versions['torch'] == '2.14.0+cu130' and versions['cuda_build'] == '13.0' and versions['transformers'] == '5.22.2' and versions['vllm'] == '0.34.0'
    need(scope != 'target' or target, 'versions do not match the requested target software')
    config = {key: meta['protocol'][key] for key in ('dtype','max_model_len','max_num_batched_tokens','max_num_seqs',
          'gpu_memory_utilization','greedy','eos_stopping','cuda_graph','chunked_prefill','prefix_caching','allow_unverified_numerics')}
    context = 4096 if model == 'Zamba2-2.7B' else 16384
    expected = dict(dtype='bfloat16', max_model_len=context, max_num_batched_tokens=8192, max_num_seqs=128,
        gpu_memory_utilization=.90, greedy=True, eos_stopping=True, cuda_graph=True, chunked_prefill=True,
        prefix_caching=True, allow_unverified_numerics=False)
    need(all(type(config[k]) is type(v) and config[k] == v for k,v in expected.items()), 'parameters differ from Figure 6 protocol')
    fixed_kv = meta.get('figure11_l20_kv_budget_bytes')
    if fixed_kv is not None:
        need(type(fixed_kv) is int and fixed_kv == 8 * 2**30 and tp == 1 and workload == 'govreport'
             and model in ('Qwen3-8B', 'LFM2-2.6B') and scope == 'target', 'wrong Figure 11 L20 extension protocol')
        config['figure11_l20_kv_budget_bytes'] = fixed_kv
    need(summary.get('kv_cache_memory_bytes') == fixed_kv and summary.get('gpu_memory_utilization') == .9 and
         summary.get('compile_model') is True, 'summary shows a different resource or compile policy')
    patches = meta['patches']
    need(isinstance(patches, dict) and all(valid_label(k) and k.endswith('.patch') and HEX64.fullmatch(v)
                                           for k, v in patches.items()), 'invalid patch provenance')
    result = {}
    for arm in ARMS:
        wr = workers[arm]
        sr = summary[arm]
        need(wr['mode'] == sr['mode'] == arm and wr['tp'] == sr['tp'] == tp, 'worker metadata does not match pair')
        need(wr['ckpt'] == sr['ckpt'] == summary['ckpt'], 'worker checkpoint does not match pair')
        need(wr['workloads'][workload] == sr['workloads'][workload], 'worker file differs from paired receipt')
        result[arm] = measurement(wr['workloads'][workload], n, max_out)
        need(math.isfinite(wr['load_s']) and wr['load_s'] >= 0, 'invalid load time')
        result[arm]['load_s'] = wr['load_s']
        need(sum(map(len, tokens[arm][workload])) == result[arm]['round_out_tokens'][0], 'raw token counts do not match the first round')
    na, ig = (result[k] for k in ARMS)
    need((na['input_tokens'],na['prompt_token_sha256']) == (ig['input_tokens'],ig['prompt_token_sha256']), 'two different prompt sets')
    g = summary['infergen_vllm']
    need(math.isfinite(g['emit_s']) and g['emit_s'] >= 0 and type(g['required_declared_fp32_agreement']) is bool and
         type(g['required_unused_checkpoint_keys_count']) is int and g['required_unused_checkpoint_keys_count'] >= 0, 'invalid emission evidence')
    model_path_scope={}
    if model=='Qwen3.5-4B':
        need(g['required_unused_checkpoint_keys_count']==312 and meta.get('qwen35_author_path_asymmetry') is True,
             'Qwen3.5 requires explicitly disclosed multimodal/text-only author-path comparison')
        model_path_scope={'qwen35_author_path_asymmetry':True}
    elif model=='Gemma3n-E2B':
        need(g['required_unused_checkpoint_keys_count']==30 and meta.get('gemma3n_shared_kv_unused_keys_sha256')==
             '3af234267719dd1d5560b77f21e2b9718b2c8b6728e42cd201c1df7192c9778e',
             'Gemma3n requires the author protocol, with the exact 30 shared-KV checkpoint keys audited')
        model_path_scope={'gemma3n_shared_kv_unused_keys_sha256':meta['gemma3n_shared_kv_unused_keys_sha256']}
    for key in ('emit_s','required_declared_fp32_agreement','required_unused_checkpoint_keys_count'):
        ig[key] = g[key]
    ratio = ig['median_tok_s'] / na['median_tok_s']
    need(abs(summary['ratio_infergen_vs_native'][workload] - ratio) <= .000051, 'upstream paired ratio mismatch')
    counts = agreement(*(tokens[k][workload] for k in ARMS), n, max_out)
    u = summary['greedy_agreement'][workload]
    need(u['first_token_match'] == f"{counts['first_token_matches']}/{n}" and
         u['exact_seq_match'] == f"{counts['exact_sequence_matches']}/{n}" and
         abs(u['mean_prefix_match_ratio'] - counts['mean_prefix_match_ratio']) <= .000051, 'token agreement mismatch')
    counts['mean_prefix_match_ratio'] = round(counts['mean_prefix_match_ratio'], 6)
    return {'schema_version':1, 'source':'independent_measurement', 'upstream_sha':BASE, 'model':model, 'workload':workload,
            'environment':scope, 'matched_pair_ratio':ratio, 'greedy_agreement':counts,
            'configuration':{**config,**model_path_scope}, 'versions':versions,
            **{k:meta[k] for k in ('run_id','model_revision','project_sha','workload_sha256','checkpoint_manifest_sha256',
               'patches','gpus','gpu','pod_exit_code','same_worker_verified','generated_smoke_tokens')}, **result}


def file_sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_input_audit(pair, path):
    audit = json.loads(path.read_text())
    need(audit['source'] == 'independent_cpu_input_audit' and audit['upstream_sha'] == BASE,
         'input audit must use the fixed author helper on CPU')
    pts = [x for x in audit['points'] if (x['model'], x['workload']) == (pair['model'], pair['workload'])]
    need(len(pts) == 1, 'missing or duplicate input audit point')
    x, = pts
    need((x['revision'], x['manifest_sha256'], x['context'], audit['dataset_sha256'][x['workload']]) ==
         (pair['model_revision'], pair['checkpoint_manifest_sha256'], pair['configuration']['max_model_len'],
          pair['workload_sha256']), 'audited revision, manifest, context or dataset does not match')
    for arm in ARMS:
        got = pair[arm]
        need((got['prompt_token_sha256'], got['input_tokens'], got['num_prompts'], got['max_out']) ==
             (x['prompt_token_sha256'], x['input_tokens'], x['requests'], x['output_cap']),
             'worker did not use the independently audited input tokens')
    return {'sha256': file_sha(path), 'prompt_token_sha256': x['prompt_token_sha256']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('summary', type=Path)
    p.add_argument('metadata', type=Path)
    p.add_argument('workload', choices=tuple(WORKLOADS))
    p.add_argument('output', type=Path)
    p.add_argument('--input-audit', type=Path, help='check both arm hashes against independent fixed-tokenizer CPU inputs')
    a = p.parse_args()
    base = a.summary.with_suffix('.arms')
    paths = {k: base / f'{k}.json' for k in ('native','infergen','native_toks','infergen_toks')}
    meta = json.loads(a.metadata.read_text())
    receipt_paths = {'summary': a.summary, **paths}
    need({k:file_sha(v) for k,v in receipt_paths.items()} == meta['private_evidence_sha256'],
         'private evidence files do not match the metadata for this run')
    files = {k:json.loads(v.read_text()) for k,v in receipt_paths.items()}
    workers = dict(zip(ARMS, (files['native'],files['infergen'])))
    tokens = dict(zip(ARMS, (files['native_toks'],files['infergen_toks'])))
    out = capture(files['summary'], workers, tokens, meta, a.workload)
    if a.input_audit is not None:
        out['independent_input_audit'] = verify_input_audit(out, a.input_audit)
    out['private_evidence_sha256'] = {k:file_sha(v) for k,v in receipt_paths.items()}
    with a.output.open('x') as stream:
        json.dump(out, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
