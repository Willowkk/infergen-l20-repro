#!/usr/bin/env python3
"""Embed the audited experiment index into the standalone Chinese HTML report."""
import argparse
from collections import Counter
from html import escape
import json
from pathlib import Path
import re

TOP = '<!-- BEGIN EXPERIMENT MATRIX -->'
BOTTOM = '<!-- END EXPERIMENT MATRIX -->'
REPOSITORY = 'https://github.com/Willowkk/infergen-l20-repro/blob/main/'
STATES = dict(Completed='完成', Partial='部分完成', Pending='待运行', Preparing='准备中',
              Queued='排队', Running='运行中', Failed='有失败回执', Blocked='已证实阻塞', Unmeasured='本次未测')


def value(obj):
    if obj is None:
        return '—'
    if isinstance(obj, dict) and all(v is None or isinstance(v, (str, int, float, bool)) for v in obj.values()):
        return '<br>'.join(f'{escape(k)}：{escape(str(v)) if v is not None else "—"}' for k,v in obj.items()) or '—'
    data = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)
    return '<details><summary>展开</summary><pre style="white-space:pre-wrap;overflow-wrap:anywhere">' + escape(data) + '</pre></details>'


def figure6_plot(index):
    """Plot same-worker target ratios; gaps remain visible, never filled with zeros."""
    rows = [r for r in index['comparisons'] if r['id'].startswith('fig6-')]
    model_names = {'qwen3-8b':'Qwen3-8B', 'qwen3-30b-a3b':'Qwen3-30B-A3B', 'qwen3.5-4b':'Qwen3.5-4B',
                   'lfm2-2.6b':'LFM2-2.6B', 'zamba2-2.7b':'Zamba2-2.7B', 'gemma3n-e2b':'Gemma3n-E2B'}
    points = []
    for r in rows:
        model, workload = r['id'][5:].rsplit('-', 1)
        points.append((model_names[model], workload, (r['independent']['values'] or {}).get('target_stack_pairs', [])))
    low, high = min([.94]+[a[-1]['matched_pair_ratio'] for _,_,a in points if a]), max([1.30]+[a[-1]['matched_pair_ratio'] for _,_,a in points if a])
    px = lambda k: 240 + 420*(k-low)/(high-low)
    baseline = px(1.0)
    box = ['<figure style="margin:1em 0"><div style="overflow-x:auto"><svg viewBox="0 0 780 432" width="780" height="432" role="img" aria-label="图6目标栈逐项吞吐比；虚线为原生和生成吞吐相同">',
           f'<path d="M {baseline:.1f} 14 V 402" stroke="#64748b" stroke-dasharray="4 4"/>',
           f'<text x="{baseline:.1f}" y="423" text-anchor="middle" fill="#475569" font-size="12">1.00×</text>']
    for i,(model,workload,arms) in enumerate(points):
        y = 20+21*i
        box.append(f'<text x="8" y="{y+4}" fill="#182b43" font-size="13">{model} / {workload}</text>')
        if not arms:
            box.append(f'<text x="685" y="{y+4}" fill="#64748b" font-size="12">未验收</text>')
            continue
        a=arms[-1]; ratio=a['matched_pair_ratio']; x=px(ratio)
        color='#b45309' if model=='Qwen3.5-4B' else '#09647c'
        box.append(f'<path d="M {baseline:.1f} {y} H {x:.1f}" stroke="{color}" stroke-width="4"/><circle cx="{x:.1f}" cy="{y}" r="4" fill="{color}"/><text x="685" y="{y+4}" fill="{color}" font-size="12">{ratio:.4f}×</text>')
    box.append('</svg></div><figcaption>目标栈 InferGen-vLLM ÷ 原生 vLLM，以两侧三轮吞吐中位数计算。橙色为作者的多模态／纯文本不对称路径；空项不计入汇总。</figcaption></figure>')
    return ''.join(box)


def figure6_startup(index):
    items=[]
    for row in index['comparisons']:
        if not row['id'].startswith('fig6-'):
            continue
        pairs=(row['independent']['values'] or {}).get('target_stack_pairs',[])
        if pairs and 'startup_observation' in pairs[-1]:
            items.append((pairs[-1],pairs[-1]['startup_observation']))
    if not items:
        return ''
    def fmt(v):
        return '未报告' if v is None else f'{v:.2f}'
    rows=[]; comparable=0; slower=0
    for p,x in items:
        a,b=(x['arms'][k]['max_rank_backbone_compile_s'] for k in ('native_vllm','infergen_vllm'))
        if a is not None and b is not None:
            comparable+=1; slower+=b>a
        rows.append(f'<tr><td>{escape(p["model"])} / {escape(p["workload"])}</td><td>{fmt(a)}</td><td>{fmt(b)}</td>'
                    f'<td><a href="{REPOSITORY}{escape(x["evidence"],quote=True)}">启动记录</a></td></tr>')
    return (f'<h4>图 6 · vLLM 启动编译观察</h4><p>{len(items)} 个已验收点有记录，其中 {comparable} 组双侧都报告了 '
            f'backbone 编译，生成侧耗时较长的有 {slower} 组。不是独立冷编译、端到端启动时间或显存峰值；四卡用最慢 rank。'
            'Qwen3.5 原生多模态与生成文本不对称，原生缺值不按零计。</p>'
            '<div style="overflow-x:auto"><table><thead><tr><th>模型 / 负载</th><th>原生（秒）</th><th>生成（秒）</th>'
            '<th>证据</th></tr></thead><tbody>'+''.join(rows)+'</tbody></table></div>')


def figure6_resources(index):
    samples=[]
    for row in index['comparisons']:
        if not row['id'].startswith('fig6-'):
            continue
        pairs=(row['independent']['values'] or {}).get('target_stack_pairs', [])
        if pairs and 'sampled_resources' in pairs[-1]:
            samples.append((pairs[-1], pairs[-1]['sampled_resources']))
    if not samples:
        return ''
    header=('<h4>图 6 · 计时段资源采样</h4><div style="overflow-x:auto"><table><thead><tr>'
            '<th>模型 / 负载</th><th>卡数</th><th>该 Worker 显存合计（GiB）</th>'
            '<th>容器 RSS（GiB）</th><th>证据</th></tr></thead><tbody>')
    rows=[]
    for pair, r in samples:
        def peaks(metric):
            return ' → '.join(f'{r["arms"][arm]["metrics"][metric]["peak_sample_bytes"]/2**30:.2f}'
                              for arm in ('native_vllm','infergen_vllm'))
        rows.append(f'<tr><td>{escape(pair["model"])} / {escape(pair["workload"])}</td><td>{pair["gpus"]}</td>'
                    f'<td>{peaks("worker_gpu_memory_used")}</td><td>{peaks("container_rss")}</td>'
                    f'<td><a href="{REPOSITORY}{escape(r["evidence"],quote=True)}">采样记录</a></td></tr>')
    return header+''.join(rows)+('</tbody></table></div><p>原生 → 生成。采样窗从首轮重置到第三轮结束日志；'
                                  '不含预热，不等同于全程峰值或逐卡峰值。未达到采样门槛的对照不列入本表。</p>')


def matrix(registry, index, project):
    rows = registry['experiments']
    compared = {row['id']:row for row in index['comparisons']}
    if len(rows) != 84 or len(compared) != 84 or {row['id'] for row in rows} != compared.keys():
        raise ValueError('registry and comparison index must cover the same 84 experiments')
    counts = Counter(row['status'] for row in rows)
    output = [TOP, '<section id="experiment-matrix"><h2>84 项逐项对照与剩余问题</h2>',
              '<p>注册表状态与作业尝试状态分开。空值是未测或没有可对齐数值，不是零。同一项在两套软件栈都有结果时只计一项。</p>',
              '<p>' + ' · '.join(f'{STATES[k]} {counts[k]}' for k in STATES if counts[k]) + '</p>']
    c = index['figure6_coverage']
    n6 = c['registered_points']
    coverage = []
    for key, label in (('target', '目标栈'), ('compatibility', '兼容栈')):
        stats = c[key]; mu = stats['geomean_ratio']
        coverage.append(f'{label} {stats["accepted_points"]}/{n6}' +
                        (f'，吞吐比几何平均 {mu:.4f}×（分母 {stats["geomean_denominator"]}）' if mu is not None else ''))
    output.append('<p>图 6：' + '；'.join(coverage) + f'；去重覆盖 {c["distinct_accepted_points"]}/{n6}。两栈不合并计算。</p>')
    t=c['target']; comparable=t['excluding_author_path_asymmetry_denominator']
    if comparable and comparable < t['geomean_denominator']:
        output.append(f'<p>去掉作者多模态／文本不对称路径后，目标栈几何平均 {t["excluding_author_path_asymmetry_geomean"]:.4f}×（分母 {comparable}）。</p>')
    agreement=t.get('first_round_agreement')
    if agreement and agreement['requests']:
        r=agreement
        output.append(f'<p>目标栈首轮共 {r["requests"]} 个请求：首 token 一致 {r["first_matches"]}/{r["requests"]}，完整序列一致 {r["exact_matches"]}/{r["requests"]}（{100*r["exact_match_fraction"]:.2f}%）。按请求加权，非准确率，也不代表三轮输出一致。</p>')
    for key, label in (('target', '目标栈'), ('compatibility', '兼容栈')):
        d=c[key].get('hash_bound_first_round_divergence')
        if d and d['requests']:
            output.append(f'<p>{label}首轮分叉（{d["points_with_bound_evidence"]}/{c[key]["accepted_points"]} 组有绑定证据）：'
                          f'{d["requests"]} 个请求中，{d["overlapping_token_divergences"]} 个在共同输出长度内换了 token，'
                          f'{d["strict_prefix_only_differences"]} 个仅表现为一侧是另一侧的严格前缀。后者也不能单凭长度判定为 EOS。</p>')
    output.append(figure6_plot(index))
    output.append(figure6_startup(index))
    output.append(figure6_resources(index))
    for stage in dict.fromkeys(row['stage'] for row in rows):
        output.extend([f'<h3>{escape(stage)}</h3>', '<div style="overflow-x:auto"><table><thead><tr><th>实验 / 状态</th><th>论文</th><th>作者复跑</th><th>独立实测</th><th>偏差、缺口及证据</th></tr></thead><tbody>'])
        for row in (x for x in rows if x['stage']==stage):
            comparison=compared[row['id']]
            if comparison['status']!=row['status']:
                raise ValueError(f'comparison index is stale for {row["id"]}')
            independent = comparison['independent']['values']
            paper = comparison['paper']
            author = comparison['author']
            cites=[]
            for ref in row['evidence']:
                if re.fullmatch(r'results/[\w.-]+\.json', ref) and (project/ref).is_file():
                    cites.append(f'<a href="{REPOSITORY}{ref}">{escape(Path(ref).stem)}</a>')
            attempts = [f'{label}：{STATES[row[key]["status"]]}' for key,label in
                        (('active_target_attempt','目标栈尝试'), ('active_compatibility_attempt','兼容栈尝试'),
                         ('active_phase_slot_attempt','分段插桩'), ('active_concurrency_attempt','并发诊断'),
                         ('active_author_scope_four_arm_attempt','作者四路径'), ('active_target_proxy_attempt','目标栈代理'),
                         ('active_smoke_attempt','单 token 功能验证')) if key in row]
            isolated = row.get('active_isolated_attempts', {})
            attempts.extend(f'{label}：{STATES[isolated[key]["status"]]}' for key,label in
                            (('handwritten','独立手写路径'),('generated','独立生成路径')) if key in isolated)
            explain = '<br>'.join(escape(str(x)) for x in (comparison['interpretation'],row.get('reason')) if x)
            detail = '<br>'.join(filter(None,[explain,*attempts,' · '.join(cites)]))
            cells=[escape(row['id'])+'<br><b>'+STATES[row['status']]+'</b>',
                   value(paper['values'])+f'<br><a href="{escape(paper["reference"], quote=True)}">论文</a>',
                   value(author['values'])+'<br>'+' · '.join(f'<a href="{escape(url, quote=True)}">作者来源 {i}</a>' for i,url in enumerate(author['references'],1)),
                   value(independent),detail or '—']
            output.append('<tr>'+''.join('<td>'+x+'</td>' for x in cells)+'</tr>')
        output.append('</tbody></table></div>')
    return '\n'.join([*output,'</section>',BOTTOM])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--check',action='store_true')
    a=p.parse_args(); project=a.project
    report=project/'docs/reproduction-report-zh.html'
    data=matrix(json.loads((project/'experiments/experiment_registry.json').read_text()),
                json.loads((project/'experiments/comparisons.json').read_text()),project)
    old=report.read_text()
    if TOP in old or BOTTOM in old:
        assert old.count(TOP)==old.count(BOTTOM)==1 and old.index(TOP)<old.index(BOTTOM)
        fresh=old[:old.index(TOP)]+data+old[old.index(BOTTOM)+len(BOTTOM):]
    else:
        anchor='<section id="recover">'
        assert old.count(anchor)==1
        fresh=old.replace(anchor,data+'\n'+anchor)
    if a.check:
        if fresh!=old:
            p.error('HTML experiment matrix is stale')
    elif fresh!=old:
        report.write_text(fresh)


if __name__=='__main__':
    main()
