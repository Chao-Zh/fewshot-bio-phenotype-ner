# -*- coding: utf-8 -*-
"""阶段五通用汇总：主表、E6 对照表、错误五分类分布图与阶段报告。

输入为 stage4/runs 与 stage5/runs 的 metrics.json，只读，不改原始 run。
"""
from __future__ import annotations

import collections
import json
import math
import os
import random
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paths as P  # noqa: E402

TAG_RE = re.compile(r"^f(\d+)_[^_]+_(D\d)_s(\d+)_(.+)$")
ERROR_ORDER = ["漏抽(未召回)", "漏抽(边界/ID未对上)", "边界错误", "多抽(FP)", "HPO映射错误"]
ERROR_LABEL = {"漏抽(未召回)": "未召回", "漏抽(边界/ID未对上)": "边界或ID漏抽",
               "边界错误": "边界错", "多抽(FP)": "多抽", "HPO映射错误": "HPO映射错"}


def load_runs():
    rows = []
    for root, tag_prefix in ((os.path.join(P.STAGE4, "runs"), "stage4"),
                             (P.RUNS, "stage5")):
        if not os.path.isdir(root):
            continue
        for name in sorted(os.listdir(root)):
            p = os.path.join(root, name, "metrics.json")
            if not os.path.exists(p):
                continue
            try:
                with open(p, encoding="utf-8") as f:
                    m = json.load(f)
            except Exception:
                continue
            tag = m.get("tag") or name
            mm = TAG_RE.match(tag)
            if not mm:
                continue
            fold, desc, seed, arm = int(mm.group(1)), mm.group(2), int(mm.group(3)), mm.group(4)
            t = m.get("test", {}).get("thr0.5", {})
            if "f1" not in t:
                continue
            rows.append(dict(
                source=tag_prefix, tag=tag, fold=fold, seed=seed, arm=arm, desc=desc,
                f1=float(t["f1"]), p=float(t.get("p", 0.0)), r=float(t.get("r", 0.0)),
                span=float(t.get("span_only", {}).get("f1", 0.0)),
                e0=float(m.get("e0", {}).get("f1", 0.0)),
                errors=dict(t.get("errors") or {}),
                per_doc=list(t.get("per_doc") or []),
                boundary=bool(m.get("boundary", 1)),
                variant=m.get("variant", "base"),
            ))
    return rows


def boot_ci(xs, n=10000, seed=13):
    if not xs:
        return float("nan"), float("nan")
    rnd = random.Random(seed)
    means = []
    for _ in range(n):
        means.append(sum(xs[rnd.randrange(len(xs))] for _ in xs) / len(xs))
    means.sort()
    return means[int(0.025 * n)], means[int(0.975 * n)]


def stats(rows):
    xs = [r["f1"] for r in rows]
    lo, hi = boot_ci(xs)
    spans = [r["span"] for r in rows if r["span"]]
    return dict(n=len(xs), mean=statistics.mean(xs), sd=statistics.pstdev(xs) if len(xs) > 1 else 0.0,
                lo=lo, hi=hi, span=statistics.mean(spans) if spans else 0.0,
                p=statistics.mean([r["p"] for r in rows]),
                r=statistics.mean([r["r"] for r in rows]))


def paired(a_rows, b_rows, delta=None):
    a = {(r["fold"], r["seed"]): r["f1"] for r in a_rows}
    b = {(r["fold"], r["seed"]): r["f1"] for r in b_rows}
    keys = sorted(set(a) & set(b))
    d = [b[k] - a[k] for k in keys]
    if not d:
        return None
    lo, hi = boot_ci(d)
    mean = statistics.mean(d)
    if delta is None:
        verdict = "对照"
    elif lo > -delta and hi < delta:
        verdict = "等价"
    elif lo > delta or hi < -delta:
        verdict = "不等价"
    else:
        verdict = "未能判定"
    return dict(n=len(d), mean=mean, lo=lo, hi=hi, verdict=verdict,
                same_sign=all(x > 0 for x in d) or all(x < 0 for x in d))


def error_svg(groups, path):
    w, h = 720, 420
    pad_l, pad_b, pad_t = 150, 70, 50
    plot_w, plot_h = w - pad_l - 30, h - pad_b - pad_t
    colors = ["#4C78A8", "#F58518", "#E45756", "#72B7B2", "#54A24B"]
    totals = []
    for name, rows in groups:
        c = collections.Counter()
        for r in rows:
            c.update(r["errors"])
        totals.append((name, c))
    mx = max(1, max(c[k] for _, c in totals for k in ERROR_ORDER))
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
           '<rect width="100%" height="100%" fill="#ffffff"/>',
           f'<text x="{pad_l}" y="26" font-size="16" font-family="sans-serif">错误五分类分布（测试折合计）</text>']
    for i, k in enumerate(ERROR_ORDER):
        y = pad_t + i * (plot_h / len(ERROR_ORDER))
        out.append(f'<text x="{pad_l-10}" y="{y+16}" text-anchor="end" font-size="12" '
                   f'font-family="sans-serif" fill="#333">{ERROR_LABEL[k]}</text>')
        for j, (name, c) in enumerate(totals):
            v = c.get(k, 0)
            bh = plot_h / len(ERROR_ORDER) * 0.7 / max(len(totals), 1)
            yy = y + j * bh + 3
            bw = v / mx * (plot_w - 60)
            out.append(f'<rect x="{pad_l}" y="{yy:.1f}" width="{bw:.1f}" height="{bh-2:.1f}" '
                       f'fill="{colors[j%len(colors)]}" opacity="0.85"/>')
            out.append(f'<text x="{pad_l+bw+5:.1f}" y="{yy+bh-6:.1f}" font-size="11" '
                       f'font-family="sans-serif" fill="#333">{v}</text>')
    out.append(f'<line x1="{pad_l}" y1="{h-pad_b+10}" x2="{w-30}" y2="{h-pad_b+10}" stroke="#999"/>')
    x0 = pad_l
    for j, (name, c) in enumerate(totals):
        out.append(f'<rect x="{x0}" y="{h-pad_b+24}" width="12" height="12" fill="{colors[j%len(colors)]}"/>')
        out.append(f'<text x="{x0+18}" y="{h-pad_b+35}" font-size="12" font-family="sans-serif">{name}</text>')
        x0 += 30 + len(name) * 12
    out.append("</svg>")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out))


def main():
    P.ensure()
    rows = load_runs()
    by_arm = collections.defaultdict(list)
    for r in rows:
        by_arm[r["arm"]].append(r)

    summary = {k: stats(v) for k, v in sorted(by_arm.items())}
    ext_path = os.path.join(P.REPORT, "extended_metrics.json")
    extended = json.load(open(ext_path, encoding="utf-8")) if os.path.exists(ext_path) else None

    e6 = {}
    for a, b in (("adamw", "muon"), ("adamw", "muon_lr2"), ("adamw", "muonridge"),
                 ("muon", "muonridge")):
        v = paired(by_arm.get(a, []), by_arm.get(b, []), delta=0.01)
        if v:
            e6[f"{b}_vs_{a}"] = v

    abl = {}
    refs = by_arm.get("s5_adamw") or by_arm.get("adamw", [])
    for arm in ("e2_d0", "e2_d1", "e3_randomneg", "e4_nobnd", "e7_filtered",
                "e5_win510s128", "e5_win510s256", "e5_trunc"):
        v = paired(refs, by_arm.get(arm, []))
        if v:
            abl[arm] = v

    error_svg([("S5 A AdamW", by_arm.get("s5_adamw") or by_arm.get("adamw", [])),
               ("B Muon", by_arm.get("muon", [])),
               ("E2 D0", by_arm.get("e2_d0", []))],
              os.path.join(P.REPORT, "error_distribution.svg"))

    L = ["# 阶段五：训练评估与消融", ""]
    L.append("> 由 `stage5/code/aggregate.py` 汇总 `stage4/runs` 与 `stage5/runs` 的 `metrics.json`。"
             "主表阈值固定 0.5，区间为 15 次 run 的 10000 次 percentile bootstrap。")
    L.append("")
    L.append("## 1. 主表")
    L.append("")
    L.append("| 臂 | n | strict F1 | sd | 95% CI | span-only F1 | P | R |")
    L.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for k, v in sorted(summary.items(), key=lambda x: (-x[1]["n"], x[0])):
        L.append(f"| {k} | {v['n']} | {v['mean']:.4f} | {v['sd']:.4f} | "
                 f"[{v['lo']:.4f}, {v['hi']:.4f}] | {v['span']:.4f} | {v['p']:.4f} | {v['r']:.4f} |")
    L.append("")
    L.append("## 2. E6 优化器对照（δ=0.0100）")
    L.append("")
    L.append("| 对照 | n | Δ | 95% CI | 判定 |")
    L.append("| --- | ---: | ---: | ---: | --- |")
    for k, v in e6.items():
        L.append(f"| {k} | {v['n']} | {v['mean']:+.5f} | "
                 f"[{v['lo']:+.5f}, {v['hi']:+.5f}] | {v['verdict']} |")
    L.append("")
    L.append("## 3. E2 至 E7 消融（相对阶段五同环境 A 臂）")
    L.append("")
    L.append("| 臂 | n | Δ | 95% CI | 方向 |")
    L.append("| --- | ---: | ---: | ---: | --- |")
    for k, v in abl.items():
        L.append(f"| {k} | {v['n']} | {v['mean']:+.5f} | "
                 f"[{v['lo']:+.5f}, {v['hi']:+.5f}] | {'同向' if v['same_sign'] else '未能判定方向'} |")
    L.append("")
    L.append("E0 为各 run 自带的无学习基线，均值为 "
             f"{statistics.mean([r['e0'] for r in rows if r['e0']]):.4f}。"
             "E1 使用 stage3 README 的五折单种子结果，不并入 15 次统计。")
    L.append("")
    L.append("## 4. 扩展指标")
    L.append("")
    L.append("HPO 映射准确率按边界完全匹配的预测统计，分母为全部阶段五 run 的边界正确匹配总数，不是去重后的文档数。分支 F1 同样汇总全部 run。")
    L.append("")
    if extended:
        L.append(f"- HPO 映射准确率：{extended.get('hpo_mapping_accuracy', 0):.4f}")
        for k, v in sorted(extended.get("branch_f1", {}).items()):
            L.append(f"- 分支 {k}：n={v['n']}，strict F1={v['f1']:.4f}")
    else:
        L.append("待 `stage5/code/predict_extended.py` 落盘逐样本预测后计算。")
    L.append("")
    L.append("## 5. 错误分布")
    L.append("")
    L.append("图中展示 S5-A、阶段四 B Muon 和 E2-D0 三臂在测试折上的错误合计，用于对照主要误差来源。")
    L.append("")
    L.append("![错误五分类分布](error_distribution.svg)")
    L.append("")

    with open(os.path.join(P.REPORT, "stage5_report.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L))
    with open(os.path.join(P.REPORT, "stage5_summary.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(dict(arms=summary, e6=e6, ablations=abl, extended=extended),
                  f, ensure_ascii=False, indent=2)
    print(f"[aggregate] {len(rows)} runs, {len(by_arm)} arms -> {P.REPORT}", flush=True)


if __name__ == "__main__":
    main()
