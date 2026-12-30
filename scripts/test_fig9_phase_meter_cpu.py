#!/usr/bin/env python3
"""Run the phase meter against actual InferGen CPU model forward and Rust scheduling."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

from fig9_phase_meter import measure_phases


def main(upstream: Path, with_conv: bool = True):
    sys.path.insert(0, str(upstream))
    import torch
    from infergen.planning import synthesize_forward
    from infergen.runtime.batch import NativeBatchEngine
    from infergen.runtime.batch.rust_runtime import RustGenerateSession

    assert torch.version.cuda is None, 'use the designated CPU stack'
    torch.set_num_threads(2)
    file = upstream / 'tests/unit/test_rust_scheduler_lockstep.py'
    spec = importlib.util.spec_from_file_location('upstream_lockstep', file)
    suite = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(suite)
    torch.manual_seed(7)
    model = suite._TinyHybridLM(vocab=64, dim=32, heads=2, with_conv=with_conv).eval()
    example = torch.arange(1, 9, dtype=torch.long)
    root = list(range(10, 34))
    prompts = [root + [38 + i, 50 - i, 40] for i in range(6)]
    with torch.no_grad():
        plan = synthesize_forward(model, example, max_length=64)
    fn = RustGenerateSession._prefill_admitted_prefix
    modes = {}
    for enabled in (False, True):
        kwargs = dict(prefix_snapshot_slots=8, prefix_snapshot_stride=8) if enabled else {}
        engine = NativeBatchEngine(plan.clone(), model.lm_head, max_batch_size=2, max_seq_len=64,
                                  use_cudagraph=False, kv_layout='paged', block_size=8,
                                  scheduler='rust', enable_prefix_cache=enabled, **kwargs)
        assert engine.prefix_cache_enabled == enabled
        if enabled:
            assert engine._prefix_pool.requires_snapshot == with_conv
        def run():
            if enabled:
                engine.reset_prefix_cache()
            return engine.generate(prompts, max_new_tokens=6, allow_unverified_numerics=True)
        reference = run()
        with measure_phases(engine) as phases:
            actual = run()
        assert reference == actual and RustGenerateSession._prefill_admitted_prefix is fn
        assert '_run_bucket_graph' not in vars(engine)
        with measure_phases(engine) as single:
            assert engine.generate(prompts[:1], max_new_tokens=1, allow_unverified_numerics=True)
        assert single['phase_samples']['decode_forward']['calls'] == 0
        n = phases['phase_samples']
        assert n['decode_forward']['calls'] > 0 and n['decode_chunk']['calls'] == 0
        assert n['prefill_prefix' if enabled else 'prefill_uncached']['calls'] > 0
        assert all(x['cuda_stream_ms'] is None for x in n.values())
        assert phases['admitted_requests'] == len(prompts) and phases['admitted_tokens'] == sum(map(len, prompts))
        assert phases['retry_admissions'] == 0 and (phases['restored_tokens'] > 0) == enabled
        for values in n.values():
            values.pop('host_ms')  # Correctness probe, not a performance comparison.
        modes['auto_cow' if enabled else 'no_cache'] = {
            'outputs_unchanged': True, 'output_tokens': sum(map(len, actual)), 'meter': phases,
            'max_new_tokens_one_had_no_decode': True,
        }
    print(json.dumps({'source':'independent_cpu_instrumentation_test', 'torch':torch.__version__,
                      'python':sys.version.split()[0], 'upstream_fixture_sha256':hashlib.sha256(file.read_bytes()).hexdigest(),
                      'scope':'Runtime hook validation on the designated CPU, tiny upstream fixture with synthetic input; no L20 timing.',
                      'fixture_has_convolution':with_conv, 'modes':modes}, indent=2))


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('upstream',type=Path)
    p.add_argument('--attention-only',action='store_true')
    a=p.parse_args()
    main(a.upstream.resolve(strict=True), with_conv=not a.attention_only)
