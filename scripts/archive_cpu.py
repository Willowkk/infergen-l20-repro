#!/usr/bin/env python3
"""Build a public allowlist-only JSON receipt from one private CPU result directory."""
import argparse
import csv
import json
import re
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('record', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    d = a.record
    env = (d / 'versions.txt').read_text().split()
    status = list(csv.DictReader((d / 'status.tsv').read_text().splitlines(), delimiter='\t'))
    phases = {r['case']: r for r in status}
    assert all(x in phases for x in ('running_example', 'paper_ablations_cpu', 'state_table', 'structural_gate'))
    for r in status:
        r['exit_code'] = int(r['exit_code'])
    freeze = (d / 'pip-freeze.txt').read_text().splitlines()
    packages = sorted(x for x in freeze if re.fullmatch(r'[A-Za-z0-9_.-]+==[A-Za-z0-9_.+-]+', x))
    log = (d / 'paper_ablations_cpu.log').read_text().splitlines()
    cases = [x for x in log if re.fullmatch(r'\[[1-4]\. [\w &()]+\] [A-Za-z0-9_=+,/;\[\](). &:\-]+', x)]
    gate = (d / 'structural_gate.log').read_text()
    suites = [{"suite": key, "passed": int(n), "total": int(k)} for key,n,k in
              re.findall(r'^\[OK\] unit/(test_\w+): (\d+)/(\d+) passed$', gate, flags=re.M)]
    results = {}
    for model in ('NanoGPT41','NanoGPT85'):
        f = d / (model + '.json')
        if not f.exists() or model not in phases:
            continue
        obj = json.loads(f.read_text())
        results[model] = {}
        for backend in ('native','vllm'):
            rows = []
            for it in obj[backend]['runs']:
                row = {key: it[key] for key in ('run','ok','total_s','mode','cap_s','plan_s','lower_s','emit_s','render_validate_s','returncode') if key in it}
                if not it['ok']:
                    err = it.get('error','')
                    row['error_type'] = err.split(':',1)[0] if re.fullmatch(r'[A-Za-z]+Error',err.split(':',1)[0]) else 'Unclassified'
                rows.append(row)
            results[model][backend] = rows
    audit = []
    if (d/'sec74.json').exists() and 'sec74' in phases:
        for raw in json.loads((d/'sec74.json').read_text()):
            row = {k:raw[k] for k in ('arch','archived_status','archived_mode','ok','current_mode','rel_err','s') if k in raw}
            err = raw.get('error','')
            if err.startswith('Unsupported: Source module is not causal'):
                row['rejection'] = 'non-causal: prefix output changes on append'
                m = re.search(r'max_abs=([\d.e+-]+)',err)
                if m:
                    row['old_row_max_abs_change'] = float(m[1])
            elif err:
                row['error_type'] = err.split(':',1)[0] if re.fullmatch(r'[A-Za-z]+Error',err.split(':',1)[0]) else 'Unclassified'
            audit.append(row)
    reg = None
    if 'cpu_regression' in phases:
        last = (d/'cpu_regression.log').read_text().splitlines()[-1]
        if last.startswith('{'):
            reg = json.loads(last)
    data = dict(schema_version=1,source='independent_measurement',run_id=d.name,
                upstream_sha=(d/'upstream-sha.txt').read_text().strip(), patches=[],
                hardware={'cpu':'Intel Xeon Platinum 8336C','threads_visible':8,'memory_mib':15768,'swap_mib':0},
                environment=dict(zip(('python','torch','transformers'),env)), packages=packages,
                status=status, mechanism_cases=cases, structural_units=suites, regression=reg, section74=audit,
                table5=results, table5_protocol={'threads':8,'input_length':16,'batch':1,'rounds_requested':3,
                'cache':'fresh per subprocess','timer_excludes_model_loading':True})
    with a.output.open('x') as out:
        json.dump(data,out,indent=2,allow_nan=False)
        out.write('\n')


if __name__ == '__main__':
    main()
