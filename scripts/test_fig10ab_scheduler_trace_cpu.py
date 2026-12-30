#!/usr/bin/env python3
"""Use actual vLLM 0.34.0 classes with explicit fixture stats (not a running engine)."""
import json
from types import SimpleNamespace

import vllm
from vllm.v1.engine.output_processor import OutputProcessor
from vllm.v1.metrics.stats import SchedulerStats

from fig10ab_scheduler_trace import trace_schedule

assert vllm.__version__ == '0.34.0'
processor = OutputProcessor(None, log_stats=True)
llm = SimpleNamespace(llm_engine=SimpleNamespace(output_processor=processor))
original = processor.update_scheduler_stats
with trace_schedule(llm, 4) as trace:
    processor.update_scheduler_stats(None)
    for n_run,n_wait,n_deferred,usage in ((0, 3, 1, .05), (2, 2, 0, .7), (3, 0, 1, .81), (2, 1, 0, .7), (0, 0, 0, 0)):
        processor.update_scheduler_stats(SchedulerStats(num_running_reqs=n_run, num_waiting_reqs=n_wait,
                                                        num_skipped_waiting_reqs=n_deferred, kv_cache_usage=usage))
assert processor.update_scheduler_stats == original
result = trace.result()
assert result['scheduler_snapshots'] == 5 and result['running_count_histogram'] == {0: 2, 2: 2, 3: 1}
assert result['peak_observed_running'] == 3 and result['peak_observed_waiting_including_deferred'] == 4
assert result['peak_observed_kv_utilization_fraction'] == .81
try:
    with trace_schedule(llm, 4) as bad:
        processor.update_scheduler_stats(SchedulerStats(num_running_reqs=5))
except ValueError:
    assert processor.update_scheduler_stats == original
else:
    raise AssertionError('wrong request count was accepted')
with trace_schedule(llm, 4) as empty:
    processor.update_scheduler_stats(None)
try:
    empty.result()
except RuntimeError:
    pass
else:
    raise AssertionError('missing scheduler snapshots must not report a peak')
print(json.dumps({'source':'independent_cpu_vllm_api_regression','vllm':vllm.__version__,
                  'scope':'Real OutputProcessor and SchedulerStats classes on the designated CPU host with fixture inputs. No scheduler or GPU model ran; the counts below are test inputs, not observations from Figure 10.',
                  'cases':{'hook_preserves_callback':True,'fixture_aggregates_verified':True,'invalid_counts_rejected':True,'empty_trace_rejected':True},
                  'fixture':result}, indent=2))
