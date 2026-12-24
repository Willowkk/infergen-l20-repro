#!/usr/bin/env python3
"""Render the independent CPU Table 5 rows. Author/paper data are explicit reference columns."""
import argparse
import html
import json
import statistics
from pathlib import Path

refs = {('NanoGPT41','native'):(3.0,3.702),('NanoGPT41','vllm'):(3.8,33.284),
        ('NanoGPT85','native'):(4.8,4.839),('NanoGPT85','vllm'):(4.5,37.155)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('receipt',type=Path)
    p.add_argument('--format',choices=('text','html'),default='text')
    a=p.parse_args()
    j=json.loads(a.receipt.read_text())
    assert j['source']=='independent_measurement'
    data=[]
    for (model,backend),(paper,author) in refs.items():
        rounds=[x['total_s'] for x in j['table5'].get(model,{}).get(backend,[]) if x['ok']]
        median=statistics.median(rounds) if len(rounds)>=3 else None
        data.append([model,backend,paper,author,median,len(rounds),rounds])
    if a.format=='text':
        print(json.dumps(data,indent=2));return
    print('<table><thead><tr><th>模型</th><th>目标</th><th>论文 / s</th><th>作者归档 / s</th><th>本次中位数 / s</th><th>有效轮数</th><th>本次原始读数 / s</th></tr></thead><tbody>')
    for row in data:
        print('<tr>'+''.join('<td>'+html.escape('未取得' if x is None else str(x))+'</td>' for x in row)+'</tr>')
    print('</tbody></table>')

if __name__=='__main__':
    main()
