#!/usr/bin/env python3
"""Opt-in Figure 9 diagnostic for the pinned Rust runtime, not original timings."""
from contextlib import contextmanager
from functools import wraps
from time import perf_counter_ns


@contextmanager
def measure_phases(engine):
    """Observe one engine.generate call; install hooks only for its duration.

    CUDA event pairs are on the current stream and are resolved once at the end.
    They include stream gaps, and are not a sum of GPU kernel execution times.
    The untracked portion includes scheduling, Python work and parts of decode.
    """
    import torch
    from infergen.runtime.batch.rust_runtime import RustGenerateSession

    if engine.scheduler_backend != 'rust' or engine._rust_sched is None:
        raise ValueError('phase meter requires the Rust scheduler')
    cuda = engine.device.type == 'cuda'
    samples = {k: [] for k in ('prefill_uncached', 'prefill_prefix', 'decode_forward', 'decode_chunk')}
    stats = dict(admitted_requests=0, retry_admissions=0, admitted_tokens=0,
                 restored_tokens=0, scheduled_suffix_tokens=0)
    tasks = []
    in_prefill = False

    def measure(phase, fn, *args, **kwargs):
        if cuda:
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            stream = torch.cuda.current_stream(engine.device)
            start.record(stream)
        before = perf_counter_ns()
        value = fn(*args, **kwargs)
        samples[phase].append(perf_counter_ns() - before)
        if cuda:
            stop.record(stream)
            tasks.append((phase, start, stop))
        return value

    def prefill_wrapper(fn, with_prefix):
        @wraps(fn)
        def wrap(session, admitted):
            nonlocal in_prefill
            if session.engine is not engine:
                return fn(session, admitted)
            for _, _, length, retry, *prefix in admitted:
                matched = int(prefix[0]) if with_prefix else 0
                if not 0 <= matched <= length:
                    raise RuntimeError('invalid admitted prefix length')
                if matched and session._prefix_pool.requires_snapshot and prefix[1] is None:
                    raise RuntimeError('stateful prefix admission is missing its snapshot')
                stats['admitted_requests'] += 1
                stats['retry_admissions'] += int(retry)
                stats['admitted_tokens'] += length
                stats['restored_tokens'] += matched
                stats['scheduled_suffix_tokens'] += length - matched
            in_prefill = True
            try:
                return measure('prefill_prefix' if with_prefix else 'prefill_uncached', fn, session, admitted)
            finally:
                in_prefill = False
        return wrap

    def chunk_wrap(fn):
        @wraps(fn)
        def wrap(session, *args, **kwargs):
            if session.engine is not engine:
                return fn(session, *args, **kwargs)
            return measure('decode_chunk', fn, session, *args, **kwargs)
        return wrap

    original_graph = engine._run_bucket_graph
    had_local = '_run_bucket_graph' in vars(engine)

    @wraps(original_graph)
    def graph(*args, **kwargs):
        if in_prefill:
            return original_graph(*args, **kwargs)
        return measure('decode_forward', original_graph, *args, **kwargs)

    originals = {name: getattr(RustGenerateSession, name) for name in
                 ('_prefill_admitted', '_prefill_admitted_prefix', '_run_cuda_chunk')}
    try:
        RustGenerateSession._prefill_admitted = prefill_wrapper(originals['_prefill_admitted'], False)
        RustGenerateSession._prefill_admitted_prefix = prefill_wrapper(originals['_prefill_admitted_prefix'], True)
        RustGenerateSession._run_cuda_chunk = chunk_wrap(originals['_run_cuda_chunk'])
        engine._run_bucket_graph = graph
        yield stats
        if not stats['admitted_requests'] or stats['admitted_tokens'] != stats['restored_tokens'] + stats['scheduled_suffix_tokens']:
            raise RuntimeError('did not observe a consistent Rust admission trace')
        gpu_ms = {k: 0.0 for k in samples}
        if tasks:
            tasks[-1][2].synchronize()  # Single stream in this benchmark.
            for phase, start, stop in tasks:
                gpu_ms[phase] += start.elapsed_time(stop)
        stats['phase_samples'] = {k: {'calls':len(v), 'host_ms':sum(v) / 1e6,
                                     'cuda_stream_ms':gpu_ms[k] if cuda else None}
                                  for k, v in samples.items()}
    finally:
        for name, fn in originals.items():
            setattr(RustGenerateSession, name, fn)
        if had_local:
            engine._run_bucket_graph = original_graph
        else:
            del engine._run_bucket_graph
