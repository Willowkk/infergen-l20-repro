#!/usr/bin/env python3
"""Measure actual LFM2 with and without HF cache on the same prompt. Not Table 1."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('govreport', type=Path)
    args = parser.parse_args()
    import torch
    import transformers
    from pyarrow import parquet
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert torch.cuda.device_count() == 1 and 'L20' in torch.cuda.get_device_name()
    def sha(path):
        with path.open('rb') as stream:
            return hashlib.file_digest(stream, 'sha256').hexdigest()
    assert sha(args.model/'model.safetensors') == '15ee648709c5d878c254882ae9539ea8c7b2ea8b863a686b60a7feb76a117b5b'
    assert sha(args.govreport) == 'd4f4fa6f96f2cb43ffcdbf5e1d39d2ce1ebff5314d0a92413211103aae3d5957'
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    data = parquet.read_table(args.govreport, columns=['report'])['report']
    ids = next(xs[:512] for row in data if (text:=row.as_py()) and len(text)>=1000 and len(xs:=tok.encode(text,add_special_tokens=True))>=512)
    prompt = torch.tensor([ids], device='cuda')
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa').cuda().eval()
    assert next(model.parameters()).dtype == torch.bfloat16

    def run(cache):
        x, state = prompt, None
        out = []
        for _ in range(16):
            res = model(input_ids=x, past_key_values=state, use_cache=cache, logits_to_keep=1)
            y = res.logits[:, -1, :].argmax(-1, keepdim=True)
            out.append(y)
            if cache:
                state = res.past_key_values
                assert state is not None
                x = y
            else:
                x = torch.cat([x, y], dim=1)
        return torch.cat(out, dim=1).tolist()[0]

    samples = {False: [], True: []}
    with torch.inference_mode():
        ref = {cache: run(cache) for cache in (False, True)}
        for i in range(3):
            for cache in ((False, True) if i % 2 == 0 else (True, False)):
                torch.cuda.synchronize()
                start = time.perf_counter()
                out = run(cache)
                torch.cuda.synchronize()
                samples[cache].append(time.perf_counter()-start)
                assert out == ref[cache] and len(out)==16
    receipt = dict(source='independent_measurement', kind='supplemental_lfm2_transformers_cache_only',
                   revision='36ed799f7024ef169ba92ffe184821835e15cc66', gpu=torch.cuda.get_device_name(),
                   torch=torch.__version__, cuda=torch.version.cuda, transformers=transformers.__version__,
                   attention='sdpa', precision='BF16', prompt_tokens=512, requests=1, output_tokens=16,
                   warmup_rounds=1, rounds_s={'recompute':samples[False], 'cache':samples[True]},
                   first_token_equal=ref[False][0]==ref[True][0], sequence_equal=ref[False]==ref[True],
                   relative_latency=statistics.median(samples[False])/statistics.median(samples[True]),
                   limits='One request; eager Transformers comparison in both arms, not torch.compile or InferGen.')
    print('INFERGEN_LFM2_HF_SUPPLEMENT='+json.dumps(receipt,allow_nan=False),flush=True)


if __name__ == '__main__':
    main()
