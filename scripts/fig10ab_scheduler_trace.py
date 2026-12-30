"""Capture the real offline vLLM scheduler snapshots; separate from reference timings."""
from collections import Counter
from contextlib import contextmanager
import math


class ScheduleTrace:
    def __init__(self, expected_requests):
        if type(expected_requests) is not int or expected_requests < 1:
            raise ValueError('a positive request count is required')
        self.limit = expected_requests
        self.hist = Counter()
        self.peak_waiting = 0
        self.peak_cache = 0.0

    def observe(self, stats):
        if stats is None:
            return
        running, waiting = stats.num_running_reqs, stats.num_waiting_reqs
        unavailable = getattr(stats, 'num_skipped_waiting_reqs', 0)
        values = running, waiting, unavailable
        if not all(type(v) is int and v >= 0 for v in values) or sum(values) > self.limit:
            raise ValueError('scheduler reported counts outside the one-cohort protocol')
        cache = stats.kv_cache_usage
        if isinstance(cache, bool) or not math.isfinite(cache) or not 0.0 <= cache <= 1.0:
            raise ValueError('invalid engine KV utilization fraction')
        self.hist[running] += 1
        self.peak_waiting = max(self.peak_waiting, waiting + unavailable)
        self.peak_cache = max(self.peak_cache, cache)

    def result(self):
        peak = max(self.hist, default=0)
        if peak == 0:
            raise RuntimeError('no positive live scheduler observations; stats may be disabled')
        return {'scheduler_snapshots': sum(self.hist.values()), 'peak_observed_running': peak,
                'peak_observed_waiting_including_deferred': self.peak_waiting,
                'peak_observed_kv_utilization_fraction': self.peak_cache,
                'running_count_histogram': dict(sorted(self.hist.items())),
                'scope': 'Scheduler snapshots forwarded to the single engine frontend, not instantaneous kernel occupancy, physical bytes or the analytical capacity estimate.'}


@contextmanager
def trace_schedule(llm, expected_requests):
    processor = llm.llm_engine.output_processor
    original = processor.update_scheduler_stats
    owned = 'update_scheduler_stats' in vars(processor)
    trace = ScheduleTrace(expected_requests)

    def record(stats):
        result = original(stats)
        trace.observe(stats)
        return result

    processor.update_scheduler_stats = record
    try:
        yield trace
    finally:
        if owned:
            processor.update_scheduler_stats = original
        else:
            del processor.update_scheduler_stats
