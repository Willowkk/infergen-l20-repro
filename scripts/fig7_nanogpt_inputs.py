#!/usr/bin/env python3
"""Compare Figure 7 NanoGPT input tokens prepared by the two author entrypoints."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

from archive_fig6_pair import BASE, WORKLOADS, file_sha, need
from fig6_input_audit import AUTHOR_HELPER_SHA256, DATA_HASHES


def digest(prompts):
    return hashlib.sha256(json.dumps(prompts, separators=(',', ':')).encode()).hexdigest()


def inspect(source, exported, load_prompts, vocab):
    rows = []
    for workload, (count, cap) in WORKLOADS.items():
        a, native_cap = load_prompts(workload, source, max_model_len=16384)
        b, worker_cap = load_prompts(workload, exported, max_model_len=16384)
        need(len(a) == len(b) == count and native_cap == worker_cap == cap, 'workload differs')
        mapped = [[x % vocab for x in seq] for seq in a]
        invalid_requests = sum(any(x >= vocab for x in seq) for seq in b)
        rows.append({'workload': workload, 'requests': count, 'output_cap': cap, 'input_tokens': sum(map(len, b)),
                     'vllm_raw_max_token_id': max(map(max, b)), 'vllm_raw_requests_with_id_outside_model_vocab': invalid_requests,
                     'vllm_raw_token_positions_outside_model_vocab': sum(x >= vocab for seq in b for x in seq),
                     'source_raw_vs_exported_raw_exact_requests': sum(x == y for x,y in zip(a,b)),
                     'native_modulo_vs_vllm_raw_exact_requests': sum(x == y for x,y in zip(mapped,b)),
                     'native_modulo_prompt_sha256': digest(mapped), 'vllm_raw_prompt_sha256': digest(b)})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('upstream',type=Path)
    p.add_argument('tokenizer',type=Path)
    p.add_argument('datasets',type=Path)
    p.add_argument('output',type=Path)
    a = p.parse_args()
    scripts = a.upstream.resolve() / 'paper-repro/scripts'
    need(file_sha(scripts/'vllm_helper.py') == AUTHOR_HELPER_SHA256, 'upstream helper differs')
    need(all(file_sha(a.datasets/f'{w}.json')==sha for w,sha in DATA_HASHES.items()), 'dataset differs')
    need(file_sha(a.tokenizer/'tokenizer.json')=='aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4',
         'expected tokenizer data, not the Git LFS pointer')
    os.environ.update(INFERGEN_DATASETS_DIR=str(a.datasets.resolve()), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    sys.path.insert(0,str(scripts))
    import torch
    from transformers import AutoTokenizer, __version__ as transformers_version
    from bench_fig7_unsupported import save_nanogpt_hf_checkpoint
    from nanogpt_models import NanoGPT41, NanoGPT85
    from vllm_helper import load_workload_prompts
    torch.set_num_threads(8)
    need(not torch.cuda.is_available(),'audit is CPU-only')
    source = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    evidence = []
    for cls in (NanoGPT41,NanoGPT85):
        torch.manual_seed(42)
        model = cls(dynamic_rope=True).eval()
        with tempfile.TemporaryDirectory(prefix='fig7-checkpoint-',dir=a.output.resolve().parent) as directory:
            ckpt=Path(directory)
            save_nanogpt_hf_checkpoint(model,ckpt,'InferGen'+cls.__name__,str(a.tokenizer.resolve()))
            cfg=json.loads((ckpt/'config.json').read_text())
            need(cfg['vocab_size']==model.vocab_size==50304, 'model vocabulary differs')
            exported = AutoTokenizer.from_pretrained(ckpt, local_files_only=True)
            evidence.append({'model':cls.__name__,'vocab_size':cfg['vocab_size'],
                             'workloads':inspect(source,exported,load_workload_prompts,cfg['vocab_size'])})
        del model
    with a.output.open('x') as f:
        json.dump({'schema_version':1,'run_id':'cpu-fig7-nanogpt-inputs-01','upstream_sha':BASE,'source':'independent_cpu_input_audit',
                   'torch':torch.__version__,'transformers':transformers_version,'dataset_sha256':DATA_HASHES,
                   'author_sources_sha256':{name:file_sha(scripts/name) for name in ('bench_fig7_unsupported.py','bench_fig6_vllm.py','vllm_helper.py')},
                   'scope':'Real author checkpoint serialization and tokenization on CPU. No CUDA decode, no assertion about what the vLLM engine will accept, no use of raw input tokens in the public output.',
                   'models':evidence},f,indent=2)
        f.write('\n')


if __name__=='__main__':
    main()
