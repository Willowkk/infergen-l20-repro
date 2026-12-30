#!/usr/bin/env python3
"""Verify same-Pod four-rank and real model markers for an accepted Figure 6 pair."""
import argparse
import json
import math
from pathlib import Path
from archive_fig6_pair import BASE, file_sha, need


def verify(stdout, pair):
    need((pair['upstream_sha'], pair['source'], pair['model'], pair['gpus'], pair['gpu'],
          pair['same_worker_verified'], pair['pod_exit_code']) ==
         (BASE, 'independent_measurement', 'Qwen3-30B-A3B', 4, 'NVIDIA L20', True, 0),
         'requires an independently accepted four-L20 same-Pod pair')
    lines = stdout.read_text().splitlines()
    need(lines.count('INFERGEN_JOB_EXIT=0') == 1 and lines.count('INFERGEN_PHASE=snapshot_verified') == 1,
         'missing or duplicate completion/checkpoint marker')
    begin, end = (lines.index(text) for text in ('INFERGEN_PHASE=snapshot_verified','INFERGEN_JOB_EXIT=0'))
    need(begin < end, 'worker markers are out of order')
    arm_marker = 'INFERGEN_VLLM_MODEL_SMOKE='
    ranks, smoke = {}, {}
    for line in lines[begin+1:end]:
        if line.startswith('{"check": "nccl-bf16"'):
            # Concurrent stdout pipes can omit the newline between whole rank records.
            # Parse complete consecutive objects only; no extraction through damaged text.
            decoder = json.JSONDecoder()
            pending = line
            while pending:
                a, offset = decoder.raw_decode(pending)
                need(isinstance(a,dict) and a.get('check')=='nccl-bf16', 'mixed record in NCCL output')
                r = a['rank']
                need(type(r) is int and r in range(4) and r not in ranks and a['payload_mib']==32 and
                     a['expected_sum']==10 and a['ok'] is True and len(a['timings_s'])==3 and
                     all(math.isfinite(t) and t>0 for t in a['timings_s']), 'invalid or repeated NCCL rank')
                ranks[r] = a['timings_s']
                pending = pending[offset:].lstrip()
        if line.startswith(arm_marker):
            a = json.loads(line[len(arm_marker):])
            key = a['generated_arch']
            need(key in (None,'InferGenQwen330BA3B') and key not in smoke and
                 a['tp']==4 and a['gpu']==['NVIDIA L20']*4 and a['output_tokens']>=1 and
                 (a['torch'],a['cuda'],a['vllm'])==tuple(pair['versions'][k] for k in ('torch','cuda_build','vllm')),
                 'invalid or repeated model smoke marker')
            smoke[key] = a['output_tokens']
    need(set(ranks)==set(range(4)) and set(smoke)=={None,'InferGenQwen330BA3B'},
         'require four valid ranks and real generation in both arms')
    return {'run_id':pair['run_id'],'environment':pair['environment'],'tp':4,'checked_ranks':sorted(ranks),
            'bf16_collective_mib':32,'bf16_collective_round_s_by_rank':ranks,
            'native_smoke_output_tokens':smoke[None],'generated_smoke_output_tokens':smoke['InferGenQwen330BA3B'],
            'private_stdout_sha256':file_sha(stdout),'scope':'Use only stdout bound to the accepted pair by independent Run/Trial/Pod verification. The checkpoint marker supplements, not replaces, individual shard hash verification.'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('same_pod_stdout',type=Path)
    p.add_argument('accepted_pair',type=Path)
    a=p.parse_args()
    print(json.dumps(verify(a.same_pod_stdout,json.loads(a.accepted_pair.read_text())),indent=2,allow_nan=False))


if __name__=='__main__':
    main()
