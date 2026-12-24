#!/usr/bin/env python3
"""Emit an inline SVG from the independently measured Figure 10(c) receipt."""
import argparse
from html import escape
import json
from pathlib import Path


def render(receipt):
    assert receipt['source'] == 'independent_measurement'
    assert receipt['kind'] == 'compatibility_fig10c_measurement'
    points = receipt['rows']
    assert [p['input_tokens'] for p in points] == [512, 2048, 8192]
    logical = [(p['bounded_state_bytes'] + p['growing_state_bytes']) / 2**20 for p in points]
    backing = [p['retained_unique_storage_bytes'] / 2**20 for p in points]
    cap = max(logical + backing) * 1.15
    xs = (94, 295, 496)
    bottom, top = 201, 44
    y = lambda v: bottom - v / cap * (bottom-top)
    parts = ['<svg viewBox="0 0 560 250" role="img" aria-label="三种输入长度的逻辑状态量与底层张量容量" style="display:block;width:100%;max-width:680px;height:auto" xmlns="http://www.w3.org/2000/svg">',
             '<title>LFM2 状态逻辑量与实际分配</title><desc>按 8192 最大上下文运行三个前缀，逻辑状态随输入增长，底层容量固定。单位 MiB。</desc>',
             '<text x="19" y="25" fill="#50627b" font-size="12">MiB</text>']
    for tick in (0, 32, 64, 96, 128):
        yy = y(tick)
        parts.append(f'<path d="M54 {yy:.2f}H534" stroke="#dbe3ee"/><text x="46" y="{yy+4:.2f}" text-anchor="end" fill="#50627b" font-size="11">{tick}</text>')
    for values, color, dash in ((backing, '#60728b', ' stroke-dasharray="7 4"'), (logical, '#1553a3', '')):
        line = ' '.join(f'{x},{y(z):.2f}' for x, z in zip(xs, values))
        parts.append(f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="3"{dash}/>')
    for x, p, z in zip(xs, points, logical):
        yy = y(z)
        parts.append(f'<circle cx="{x}" cy="{yy:.2f}" r="4" fill="#1553a3"/><text x="{x}" y="{yy-9 if z<100 else yy+20:.2f}" text-anchor="middle" fill="#1553a3" font-size="12" font-weight="bold">{z:.2f}</text>')
        parts.append(f'<text x="{x}" y="222" text-anchor="middle" fill="#50627b" font-size="12">{escape(str(p["input_tokens"]))}</text>')
    parts.append('<text x="294" y="244" text-anchor="middle" fill="#50627b" font-size="12">输入 token 数（分组轴）</text></svg>')
    return ''.join(parts)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('receipt', type=Path)
    args = cli.parse_args()
    print(render(json.loads(args.receipt.read_text())))


if __name__ == '__main__':
    main()
