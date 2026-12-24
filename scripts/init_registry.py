#!/usr/bin/env python3
"""Print the initial public registry; does not overwrite any existing run state."""
import json

BASE = 'e2a69855bb0de3663abef45b182dbc20e01dac01'
CORE = ('Qwen3-8B', 'Qwen3-30B-A3B', 'Qwen3.5-4B', 'Zamba2-2.7B', 'LFM2-2.6B', 'Gemma3n-E2B')
TAIL = ('Ouro-2.6B', 'NanoGPT41', 'NanoGPT85')
MAIN = ('Qwen3-8B', 'LFM2-2.6B')
WORKLOADS = ('sharegpt', 'humaneval', 'govreport')
rows = []

def add(stage, figure, model, workload, backends, hardware='L20', **params):
    identity = '-'.join((figure, model, workload)).lower()
    assert all(r['id'] != identity for r in rows), identity
    rows.append(dict(id=identity, stage=stage, figure=figure, model=model, workload=workload,
                     backends=backends, hardware=hardware, params=params, status='Pending', evidence=[]))

for case in ('running_example', 'paper_ablations_cpu', 'state_table', 'structural_gate', 'no_arch_dispatch', 'cpu_regression'):
    add('P0', 'mechanism', 'fixtures', case, ['native'], 'Linux CPU')
add('P0', 'sec74', '12-small-configs', 'fp32-audit', ['native'], 'Linux CPU', max_rel=1e-4)
for model in CORE + TAIL:
    add('P0', 'table5', model, 'cold-compile', ['native', 'vllm-codegen'], 'Linux CPU',
        threads=8, batch=1, prompt_tokens=16, rounds=3)
for model in MAIN:
    for length in (512, 2048, 8192):
        add('P1', 'table1-fig8ab', model, f'govreport-{length}', ['torch.compile-recompute', 'native'],
            prompt_tokens=length, requests=8, output_tokens=128, batch=1, dtype='BF16')
for model in CORE:
    for workload, prompts, outputs in zip(WORKLOADS, (256,164,64), (512,256,256)):
        tp = 4 if model == 'Qwen3-30B-A3B' else 1
        add('P1', 'fig6', model, workload, ['vllm', 'infergen-vllm'], '4× L20 (same host)' if tp == 4 else 'L20',
            tp=tp, requests=prompts, max_output=outputs, max_context=16384, batched_tokens=8192,
            max_seqs=128, memory_fraction=.90, rounds=3, prefix_cache=True, chunked_prefill=True, cuda_graph=True)
for model in MAIN:
    for workload in ('sharegpt_3turn', 'overlap_50', 'overlap_75'):
        add('P2', 'fig9', model, workload, ['no-cache-paged', 'auto-cow', 'dense'],
            output_tokens=128, requests=96 if workload=='sharegpt_3turn' else 64, paper_kv_budget_gib=8)
for budget in (256, 1024):
    add('P2', 'fig10ab', 'Gemma3n-E2B', f'govreport-{budget}mib', ['independent-kv', 'shared-kv', 'vllm'],
        budget_mib=budget, requests=32, prompt_tokens=2048, output_tokens=128)
for length in (512,2048,8192):
    add('P2', 'fig10c', 'LFM2-2.6B', f'length-{length}', ['native-actual-state', 'full-history-estimate'], prompt_tokens=length)
for model in TAIL:
    for workload in WORKLOADS:
        add('P3', 'fig7', model, workload, ['torch.compile-recompute', 'serial', 'native', 'infergen-vllm'])
for model in MAIN:
    for batch in (1,16):
        add('P3', 'fig8cd', model, f'govreport-b{batch}', ['mapping-off', 'mapping-on'], requests=16,
            prompt_tokens=2048, output_tokens=128, batch=batch, public_off_path='Transformers proxy only')
    add('P3', 'fig11ab-l20-extension', model, 'govreport', ['vllm', 'infergen-vllm'], tp=1, budget_gib=8, requests=64)
    for hw in ('RTX 5090', 'A100 80 GB', 'H200'):
        add('P3', 'fig11ab-original', model, 'govreport-' + hw.lower().replace(' ', '-'),
            ['vllm', 'infergen-vllm'], hw, scope='out-of-scope hardware')
    for engine in ('vllm', 'sglang', 'transformers'):
        for workload in ('sharegpt', 'govreport'):
            add('P3', 'fig11cd', model, f'{workload}-{engine}', [engine, f'infergen-{engine}'])

if __name__ == '__main__':
    print(json.dumps({'schema_version': 1, 'upstream_sha': BASE,
                      'statuses': ['Pending','Preparing','Queued','Running','Completed','Failed','Blocked','Partial','Unmeasured'],
                      'experiments': rows}, indent=2, ensure_ascii=False))
