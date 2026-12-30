#!/usr/bin/env python3
"""Check planned suffix work and outputs with real LFM2 weights and Rust on CPU, not Fig. 9 timing."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from fig9_phase_meter import measure_phases
from fig9_prefix_availability import BASE, DATA, sha
from verify_snapshot import verify


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('upstream', 'snapshot', 'manifest', 'datasets', 'output'):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    source = a.upstream.resolve(strict=True)
    g = ['git', '-C', str(source)]
    if subprocess.check_output(g+['rev-parse','HEAD'],text=True).strip() != BASE or subprocess.check_output(g+['status','--porcelain','--untracked-files=no']):
        raise ValueError('expected pinned author tree')
    snap = verify(a.manifest, a.snapshot)
    if (snap['model'], snap['revision']) != ('LiquidAI/LFM2-2.6B', '36ed799f7024ef169ba92ffe184821835e15cc66'):
        raise ValueError('unexpected checkpoint')
    if any(sha(a.datasets / file) != digest for file,digest in DATA.items()):
        raise ValueError('unexpected workloads')
    os.environ.update(INFERGEN_DATASETS_DIR=str(a.datasets.resolve()), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    sys.path[:0] = [str(source), str(source/'paper-repro/scripts')]
    import torch
    import transformers
    from bench_fig9_cow import build_workloads
    from infergen.planning import synthesize_forward
    from infergen.runtime.batch import NativeBatchEngine

    if torch.version.cuda is not None:
        raise ValueError('this is a CPU mechanism diagnostic only')
    torch.set_num_threads(8)
    tok = transformers.AutoTokenizer.from_pretrained(a.snapshot, local_files_only=True)
    trace = build_workloads(tok)['sharegpt_3turn']
    # Keep the first two qualifying sessions: leading context retained, two turns,
    # at least one shared page and at least one separately evaluated token.
    pairs = []
    for i in range(32):
        left, right = trace[i][:160], trace[i+32][:160]
        n = next((k for k,(l,r) in enumerate(zip(left,right)) if l != r), min(len(left),len(right)))
        if n >= 32 and left != right and len(right) > n:
            pairs.append((left,right))
            if len(pairs) == 2:
                break
    if len(pairs) != 2:
        raise RuntimeError('fixed workload did not contain two eligible sessions')
    prompts = [pair[turn] for turn in (0,1) for pair in pairs]
    model = transformers.AutoModelForCausalLM.from_pretrained(a.snapshot, dtype=torch.bfloat16,
                 attn_implementation='eager', local_files_only=True).eval()

    class Trunk(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.model = m.model

        def forward(self, tokens):
            return self.model(tokens.unsqueeze(0),use_cache=False).last_hidden_state.squeeze(0)

    with torch.no_grad():
        prog = synthesize_forward(Trunk(model).eval(),torch.arange(16,dtype=torch.long),
                                  max_length=192,external_libraries=('transformers',))
    rows, tokens = {}, {}
    for enabled in (False,True):
        label = 'auto_cow' if enabled else 'no_cache'
        engine = NativeBatchEngine(prog.clone(),model.get_output_embeddings(),max_batch_size=1,
                   max_seq_len=192,use_cudagraph=False,kv_layout='paged',block_size=16,
                   scheduler='rust',enable_prefix_cache=enabled,
                   **({'prefix_snapshot_stride':16,'prefix_snapshot_slots':32} if enabled else {}))
        if not engine.prefix_cache_enabled == enabled:
            raise RuntimeError('cache mode differs')
        with measure_phases(engine) as phases:
            tokens[label] = engine.generate(prompts,max_new_tokens=4,allow_unverified_numerics=True)
        for row in phases['phase_samples'].values():
            row.pop('host_ms')
        if any(len(x)!=4 for x in tokens[label]) or len(tokens[label])!=len(prompts):
            raise RuntimeError('invalid token count')
        rows[label] = {'phase_counts':phases,'cache_stats':engine.prefix_cache_stats() if enabled else None}
        del engine
    if rows['auto_cow']['phase_counts']['restored_tokens'] <= 0:
        raise RuntimeError('no actual prefix restoration observed')
    out = {'schema_version': 1, 'run_id':'cpu-fig9-lfm2-full-weight-01','upstream_sha':BASE,
           'source':'independent_cpu_model_diagnostic','model':snap['model'],'revision':snap['revision'],
           'weight_bytes':snap['weight_bytes'],'manifest_sha256':sha(a.manifest),'datasets_sha256':DATA,
           'script_sha256':sha(Path(__file__)), 'phase_meter_sha256':sha(Path(__file__).with_name('fig9_phase_meter.py')),
           'torch':torch.__version__,'transformers':transformers.__version__,'threads':8,'dtype':'BF16',
           'prefix_snapshot_stride':16,'prefix_snapshot_slots':32,'block_size':16,'max_batch_size':1,
           'requests':len(prompts),'input_lengths':list(map(len,prompts)),'output_tokens_per_request':4,
           'input_sha256':hashlib.sha256(json.dumps(prompts,separators=(',',':')).encode()).hexdigest(),
           'rows':rows,'first_token_matches':sum(x[0]==y[0] for x,y in zip(*tokens.values())),
           'complete_sequence_matches':sum(x==y for x,y in zip(*tokens.values())),
           'allow_unverified_numerics':True,
           'scope':'Two selected real ShareGPT sessions and four requests; capped input and decode; reference CPU convolution, separate from Figure 9 L20 performance and physical I/O.'}
    with a.output.open('x') as f:
        json.dump(out,f,indent=2,allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
