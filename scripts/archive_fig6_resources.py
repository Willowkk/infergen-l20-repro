#!/usr/bin/env python3
"""Export sampled worker resources for the timed Figure 6 arms, without platform identifiers."""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import re
from statistics import median

from archive_fig6_pair import ARMS, BASE, file_sha, need


def stamp(text):
    year = int(text.split('-', 1)[0])
    if year <= 9999:
        return datetime.fromisoformat(text).timestamp()
    # Historical TLS responses can render integer epoch milliseconds as seconds.
    # Shift by whole Gregorian cycles to parse the extended year without loss.
    shift = (year - 2000) // 400 * 400
    folded = datetime.fromisoformat(str(year - shift) + text[len(str(year)):])
    return (folded.timestamp() + shift // 400 * 146097 * 86400) / 1000


def get_series(obj, metric, field, pod_name, tag):
    selected = []
    pattern = re.compile(r'[a-z0-9]+-arnold-' + re.escape(pod_name) + r'-[0-9a-f]{8}') if tag == '_pod_name' else None
    for entry in obj['total']:
        if not entry.get('payload') or not entry.get('data'):
            continue
        payload = entry['payload']
        q = json.loads(payload) if isinstance(payload, str) else payload
        qs = q.get('queries', [])
        if not any((x.get('metric'), x.get('multiFieldExpr') or None) == (metric, field) for x in qs):
            continue
        for s in entry['data']:
            if not isinstance(s, dict) or s.get('metric') != metric:
                continue
            ident = s.get('tags', {}).get(tag, '')
            if ident == pod_name or (pattern is not None and pattern.fullmatch(ident)):
                selected.append(s)
    need(len(selected) == 1, f'need one exact-pod time series for {metric} {field}')
    vals = sorted((int(t), v) for t, v in selected[0]['dps'].items())
    need(len(vals) > 2 and all(math.isfinite(v) and v >= 0 for _, v in vals), 'invalid source resource samples')
    return vals


def collect(pair, tls, pod):
    need(not tls['truncated'] and str(tls['pod']) == str(pod['sid']) and pod['exit_status'] == 0, 'wrong or incomplete TLS / pod receipt')
    start, end = (stamp(pod[k]) for k in ('start_at', 'stop_at'))
    label, work = pair['model'], pair['workload']
    ends = {a: [] for a in ARMS}
    resets = {a: [] for a in ARMS}
    rx = re.compile(rf'\[({'|'.join(ARMS)})\]\[{re.escape(label)}\]\[{re.escape(work)}\] round ([123])/3: (\d+) tok / ([\d.]+)s = ([\d.]+) tok/s')
    repairs = set()
    for page in tls['pages']:
        for line in page['data'] or []:
            if line.get('kubernetes_pod_name') != pod['pod_name'] or not line.get('pod_file_path', '').endswith('/stdout'):
                continue
            msg = line['content'].strip()
            for arm in ARMS:
                if msg == f'INFERGEN_PREFIX_RESET_OK {arm} {work}':
                    resets[arm].append(stamp(line['emitted_at']))
                    repairs.add(int(line['emitted_at'].split('-', 1)[0]) > 9999)
            if m := rx.fullmatch(msg):
                arm, i, tokens, elapsed, rate = m.groups()
                i = int(i) - 1
                p = pair[arm]
                need(int(tokens) == p['round_out_tokens'][i] and abs(float(elapsed) - p['round_wall_s'][i]) <= .00056
                     and abs(float(rate) - p['round_tok_s'][i]) < .0051, 'TLS timing is not the accepted pair')
                ends[arm].append((i, stamp(line['emitted_at'])))
                repairs.add(int(line['emitted_at'].split('-', 1)[0]) > 9999)
    need(len(repairs) == 1, 'ambiguous TLS timestamp encoding')
    windows = {}
    for arm in ARMS:
        t = sorted(resets[arm])
        rounds = sorted(ends[arm])
        need(len(t) == 4 and [i for i, _ in rounds] == [0, 1, 2], 'missing or duplicate exact-arm TLS markers')
        r = [x for _, x in rounds]
        need(start <= t[0] < t[1] < r[0] <= t[2] < r[1] <= t[3] < r[2] <= end, 'TLS clocks disagree with exact Pod lifetime or reset ordering')
        elapsed = r[-1] - t[1]
        need(abs(elapsed - sum(pair[arm]['round_wall_s'])) <= 30, 'TLS wall interval inconsistent with timed rounds')
        windows[arm] = (t[1], r[-1])
    need(windows[ARMS[0]][1] < windows[ARMS[1]][0], 'overlapping or reversed experiment-arm intervals')
    return windows, 'epoch_milliseconds_rendered_as_seconds_corrected' if repairs == {True} else 'standard_utc'


def sample(series, lower, upper):
    inside = [(round(t - lower, 3), v) for t, v in series if lower < t < upper]
    need(len(inside) >= 3, 'insufficient interior resource samples')
    return {'sample_count': len(inside), 'source_median_sample_spacing_s': median(b[0] - a[0] for a, b in zip(series, series[1:])),
            'peak_sample_bytes': max(v for _, v in inside), 'relative_second_and_bytes': inside}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('pair', 'origin', 'pods', 'tls', 'gpu', 'host', 'output'):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    read = lambda path: json.loads(path.read_bytes())
    pair, origin, tls = (read(x) for x in (a.pair, a.origin, a.tls))
    need((pair['source'], pair['upstream_sha'], pair['environment'], pair['pod_exit_code'], pair['same_worker_verified'])
         == ('independent_measurement', BASE, 'target', 0, True) and pair['gpu']=='NVIDIA L20', 'requires an accepted L20 target pair')
    gpus=pair['gpus']
    need(gpus==1 or (gpus==4 and pair['model']=='Qwen3-30B-A3B' and pair['tp4_verified']['tp']==4
         and pair['tp4_verified']['checked_ranks']==[0,1,2,3]), 'requires single L20 or separately verified TP=4')
    need(all(str(origin[k]) == str(tls[k]) for k in ('trial', 'pod')), 'TLS is not from the accepted pair origin')
    pod, = [r for r in read(a.pods)['data'] if str(r['sid']) == str(origin['pod'])]
    need((str(pod['trial_sid']), str(pod['job_run_sid'])) == (str(origin['trial']), str(origin['run'])), 'Pod response differs from accepted run or trial')
    windows, clock = collect(pair, tls, pod)
    gpu, host = read(a.gpu), read(a.host)
    series = {
        'worker_gpu_memory_used': get_series(gpu, 'lab.arnold.instance_monitor.gpu_mem_used', None, pod['pod_name'], 'pod_name'),
        'container_rss': get_series(host, 'tce.container.mem_usage.mt', 'rss', pod['pod_name'], '_pod_name'),
        'container_memory_used': get_series(host, 'tce.container.mem_usage.mt', 'used', pod['pod_name'], '_pod_name'),
    }
    capacity = {v for _, v in get_series(gpu, 'lab.arnold.instance_monitor.gpu_mem_total', None, pod['pod_name'], 'pod_name')}
    need(len(capacity)==1 and 44*2**30*gpus<=next(iter(capacity))<=48*2**30*gpus,
         'worker framebuffer capacity does not match allocation')
    need(max(v for _,v in series['worker_gpu_memory_used'])<=next(iter(capacity)), 'GPU usage exceeds worker capacity')
    receipt = dict(schema_version=1, source='sampled_independent_worker_telemetry', upstream_sha=BASE, gpus=gpus,
                   gpu_memory_scope='sum_across_allocated_worker_gpus', gpu_memory_capacity_bytes=next(iter(capacity)),
                   run_id=pair['run_id'], model=pair['model'], workload=pair['workload'], accepted_pair_sha256=file_sha(a.pair),
                   private_evidence_sha256={k: file_sha(getattr(a, k)) for k in ('origin', 'pods', 'tls', 'gpu', 'host')},
                   utc_clock_encoding=clock, whole_run_or_instantaneous_peak=False, arms={
                       arm: dict(window_duration_s=round(upper - lower, 3),
                                 metrics={k: sample(seq, lower, upper) for k, seq in series.items()})
                       for arm, (lower, upper) in windows.items()},
                   scope='Exact successful Worker and same timed outputs. Samples strictly inside the interval from the first timed cache reset through the final round log. Excludes smoke, warmup and most startup. These are sampled container/worker maxima, not instantaneous, per-process, allocator or whole-arm peaks.' )
    with a.output.open('x') as f:
        json.dump(receipt, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
