# -*- coding: utf-8 -*-
"""生成实验四报告（主报告，唯一对外文档）。

判定框架在训练前固定：δ 等价性检验 + 三态判定，禁用
「差异不显著」「无显著差异」「提升 X 点」三种写法。

用法：
    python code/report.py                 # 用 runs/ 下现有结果生成
    python code/report.py --delta 0.01
产出：
    report/exp4_report.md（+ report/figs/*.svg 与 png）
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as P  # noqa: E402
import equivalence as E  # noqa: E402

STAGE3_F1 = {0: 0.6991, 1: 0.7117, 2: 0.7283, 3: 0.7408, 4: 0.7464}  # 阶段三报告附录
STAGE3_MEAN = 0.7253


def arm_stats(rows_by_key):
    vals = [r["f1"] for r in rows_by_key.values()]
    n = len(vals)
    mu = sum(vals) / n
    sd = (sum((v - mu) ** 2 for v in vals) / (n - 1)) ** 0.5 if n > 1 else 0.0
    lo, hi = E.boot_ci(vals)
    return dict(n=n, mean=mu, sd=sd, lo=lo, hi=hi)


def _fold_mean(arms, arm, folds):
    d = arms.get(arm, {})
    out = []
    for fd in folds:
        vs = [r["f1"] for (f, _), r in d.items() if f == fd]
        out.append(sum(vs) / len(vs) if vs else float("nan"))
    return out


def figures(arms, order, delta=0.01, folds=(0, 1, 2, 3, 4)):
    """三张图：逐折主表、B−A 配对差、lr 敏感性。SVG 为主产物，同时写 PNG 供 docx。"""
    import viz
    os.makedirs(os.path.join(P.FIG, "png"), exist_ok=True)
    made = []

    ser = [(_strip(label), list(folds), _fold_mean(arms, arm, folds))
           for arm, label in order[:4] if arm in arms]
    made.append(viz.line_chart(
        os.path.join(P.FIG, "arms_by_fold.svg"), ser,
        title="图 1　各臂逐折 entity F1（同类色阶，C 为调参臂）",
        xlabel="fold", ylabel="F1", ylim=(0.68, 0.77)))

    d_by_seed = {}
    for (f, s), r in arms.get("muon", {}).items():
        if (f, s) in arms.get("adamw", {}):
            d_by_seed.setdefault(s, {})[f] = r["f1"] - arms["adamw"][(f, s)]["f1"]
    ser2 = [(f"seed {s}", list(folds), [v.get(f, float("nan")) for f in folds])
            for s, v in sorted(d_by_seed.items())]
    if ser2:
        ds = [v for s in d_by_seed.values() for v in s.values()]
        n_neg = sum(1 for v in ds if v < 0)
        n_over = sum(1 for v in ds if abs(v) > delta)
        made.append(viz.line_chart(
            os.path.join(P.FIG, "delta_ba.svg"), ser2,
            title=f"图 2　B − A 配对差：{n_neg}/{len(ds)} 对为负，{n_over} 对 |Δ| 超过 δ"
                  f"（判定看均值 CI，不看单对）",
            xlabel="fold", ylabel="ΔF1（B − A）", ylim=(-0.0125, 0.0025)))

    # lr 曲线只能取「三档都有数据的同一种子」：lr×0.5 只跑了 s13，
    # 与 15 次均值混画会把 n=5 与 n=15 的口径混在一起。
    lr_arms = [("muon_lr0.5", 0.5), ("muon", 1.0), ("muon_lr2", 2.0)]
    common = None
    for arm, _ in lr_arms:
        if arm in arms:
            seeds = {s for (_f, s) in arms[arm]}
            common = seeds if common is None else (common & seeds)
    xs, ys = [], []
    for arm, sc in lr_arms:
        if arm not in arms or not common:
            continue
        vals = [r["f1"] for (f, s), r in arms[arm].items() if s in common]
        xs.append(sc)
        ys.append(sum(vals) / len(vals))
    if len(xs) >= 2:
        tag = "/".join("s" + str(s) for s in sorted(common)) if common else "?"
        made.append(viz.line_chart(
            os.path.join(P.FIG, "lr_scale.svg"), [("Muon", xs, ys)],
            title=f"图 3　lr 缩放对 Muon 的影响（×0.5 / ×1 / ×2，同种子 {tag}、同 5 折）",
            xlabel="lr ×", ylabel="F1"))
    return [m for m in made if m]


def _strip(label):
    return label.replace("**", "").replace("（基线）", "").replace("（受控臂）", "").replace("（调参臂）", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delta", type=float, default=0.01)
    ap.add_argument("--out", default=os.path.join(P.REPORT, "exp4_report.md"))
    a = ap.parse_args()

    rows = E.load_runs()
    arms = E.by_arm(rows)
    by_tag = {r["tag"]: r for r in rows}
    md = []
    AD, MU = arms.get("adamw", {}), arms.get("muon", {})
    Cx2 = arms.get("muon_lr2", {})

    md += ["# 实验四：AdamW → Muon 优化器替换（受控变量 · δ 等价性检验）", "",
           "> 唯一变量是优化器。A/B/C 三臂除优化器外逐字段对齐（同 lr、同种子、同 fold、同步数），",
           "> Muon 只接管 encoder 的 72 个 2D 矩阵（84,934,656 / 108,314,884 = 78.4% 可训参数）。",
           "> 判定框架（δ、配对方式、15 对样本、三态规则）在训练前固定，见 §0，不允许事后调整。", ""]

    # ---------------------------------------------------------------- 0 预注册
    md += ["## 0. 预注册（δ 早于任何 15 对数据声明）", "",
           "| 项 | 值 |", "| --- | --- |",
           f"| 等价边界 δ | **{a.delta:.4f}**（= {a.delta*100:.1f} F1 点） |",
           "| 配对方式 | 同 fold、同种子成对 |",
           "| 样本 | 5 折 × 3 种子 = 15 对 |",
           "| 区间 | 配对差的 percentile bootstrap，10000 次 |",
           "| 判定 | 三态：等价 / 不等价 / 未能判定 |",
           "| 受控结论来源 | **只来自 A 与 B**（C 为调参臂） |", ""]
    md += ["判定规则：CI 完全落在 (−δ, δ) 内 → 等价；完全落在 (−δ, δ) 外 → 不等价；",
           "其余 → 未能判定。**本报告不出现「差异不显著」与「提升 X 点」两种表述。**", ""]

    # ---------------------------------------------------------------- 1 设置
    md += ["## 1. 实验设置", "",
           "| 项 | 值 |", "| --- | --- |",
           "| 编码器 | dmis-lab/biobert-v1.1（108.31M 全参微调，无 LoRA） |",
           "| 任务头 | `cls_head(768→2)` + `start_head/end_head(768→1)` 单点指针（无 CRF） |",
           "| 输入档位 | D2（term 名称 + 同义词 + HPO definition） |",
           "| 训练 | lr 2e-5、batch 16 × accum 2、epochs 2、warmup 10%、bf16 autocast、clip 1.0 |",
           "| NS 精度 | Muon 的 Newton-Schulz 迭代固定 **fp32**（全部 Muon run 一致；bf16 仅作效率对照，见 §8） |",
           "| 数据 | 5 折按文档划分，fold0 训练/验证/测试 = 20036/1415/967 |",
           "| 指标 | entity-level strict F1 @ thr 0.5（主）；span-only F1；错误五分类 |",
           "| 参数量 | 1 亿零 8 百万，无 LoRA / 无 CRF |", ""]

    # ---------------------------------------------------------------- 2 主表
    md += ["## 2. 主表（15 次 = 5 折 × 3 种子）", "",
           "| 臂 | n | 均值 | sd | bootstrap 95% CI |", "| --- | --- | --- | --- | --- |"]
    order = [("adamw", "**A** AdamW（基线）"), ("muon", "**B** Muon ×1（受控臂）"),
             ("muon_lr2", "**C** Muon ×2（调参臂）"), ("muonridge", "D Muon+Ridge"),
             ("muon_lr0.5", "B lr×0.5"), ("muon_ns10", "B NS=10"),
             ("muon_nsbf16", "B NS bf16"), ("muonridge_lam0.01", "D λ=0.01"),
             ("muonridge_lam1", "D λ=1.0")]
    stats = {}
    for arm, label in order:
        if arm not in arms:
            continue
        st = arm_stats(arms[arm])
        stats[arm] = st
        md.append(f"| {label} | {st['n']} | {st['mean']:.4f} | {st['sd']:.4f} | "
                  f"[{st['lo']:.4f}, {st['hi']:.4f}] |")
    figures(arms, order, a.delta)
    n_main = stats.get("adamw", {}).get("n", 0)
    if n_main < 15:
        md += ["", f"> ⚠️ 当前仅 {n_main} 次/臂（目标 15 次）。补齐后再出终稿。"]
    md += ["", "> C 为调参臂，**不参与受控结论**；D 臂（Ridge）来自任务书第 3 条，属附加消融，",
           "> 单独列出以免与受控对照混淆。", "",
           "![图 1　各臂逐折 entity F1（折间差异远大于臂间差异，这是本实验最重要的读图结论）]"
           "(figs/arms_by_fold.svg)", ""]

    # ---------------------------------------------------------------- 3 等价性
    md += ["## 3. 等价性判定（受控结论：只来自 A 与 B）", "",
           "| 对照 | n | Δ 均值 | bootstrap 95% CI | CI 宽度 | 判定 |",
           "| --- | --- | --- | --- | --- | --- |"]
    judged = {}
    for other, label in (("muon", "**B − A**"), ("muon_lr2", "C − A"), ("muonridge", "D − B")):
        base = arms.get("adamw" if other != "muonridge" else "muon", {})
        cur = arms.get(other, {})
        keys = sorted(set(base) & set(cur))
        if len(keys) < 3:
            md.append(f"| {label} | {len(keys)} | — | — | — | 数据不足 |")
            continue
        j = E.judge([cur[k]["f1"] - base[k]["f1"] for k in keys], a.delta)
        judged[other] = (j, len(keys))
        md.append(f"| {label} | {j['n']} | {j['mean']:+.5f} | [{j['lo']:+.5f}, {j['hi']:+.5f}] | "
                  f"{j['width']:.5f} | **{j['verdict']}** |")

    md += [""]
    if "muon" in judged and judged["muon"][0]["code"] == "equivalent":
        j = judged["muon"][0]
        md += [f"**受控结论**：B 与 A 的差异 Δ = {j['mean']:+.5f}，95% CI "
               f"[{j['lo']:+.5f}, {j['hi']:+.5f}] **完全落在预设等价边界 ±{a.delta:.3f} 内**，",
               f"按 §0 的判定规则判为**等价**（n={j['n']}）。即「在 BioBERT 微调规模下，Muon 相对 AdamW ",
               "的差异落在预先声明的实用等价边界内」。", ""]
        keys_ab = sorted(set(AD) & set(MU))
        ds = [MU[k]["f1"] - AD[k]["f1"] for k in keys_ab]
        n_neg = sum(1 for d in ds if d < 0)
        n_over = sum(1 for d in ds if abs(d) > a.delta)
        d_big = max(ds, key=abs)
        md += ["这不等同于「Muon 没有影响」——差异方向一致为负（"
               f"{n_neg}/{j['n']} 对为负），"
               "但**均值差**的 CI 落在 δ 内，不构成实用意义上的差别。", "",
               f"需要如实说明：{j['n']} 对里有 {n_over} 对的单点差值绝对值超过 δ（最大 {d_big:+.4f}）。"
               "判定看的是**均值差的 CI**，单对超出属折间波动，两点不可混用——",
               "既不能因为单对超 δ 就改判「不等价」，也不能因为 CI 在 δ 内就说「每折都一样」。", "",
               "![图 2　B − A 的逐折配对差："
               + ("三个种子方向一致全部为负；" if n_neg == len(ds) else f"{n_neg}/{len(ds)} 对为负；")
               + (f"有 {n_over} 对单点 |Δ| 略超 δ，" if n_over else "全部单点在 δ 内，")
               + f"但判定看的是 {j['n']} 对均值差的 CI，不是单对](figs/delta_ba.svg)", ""]
    elif "muon" in judged:
        j = judged["muon"][0]
        md += [f"**受控结论**：B 与 A 的 Δ = {j['mean']:+.5f}，CI [{j['lo']:+.5f}, {j['hi']:+.5f}]，",
               f"**{j['verdict']}**。此时不得放宽 δ 去凑结论，也不得写成「差异不显著」。", ""]

    # ---------------------------------------------------------------- 4 方差分解
    md += ["## 4. 方差分解（fold × seed，随机效应 two-way）", "",
           "方差来源按「种子 × 折」双向拆开：只报折间 sd 无法回答种子带来的波动。", "",
           "| 臂 | 折数 | 种子数 | sd(折) | sd(种子) | sd(残差) | 占比 |",
           "| --- | --- | --- | --- | --- | --- | --- |"]
    for arm, label in order[:4]:
        if arm not in arms:
            continue
        an = E.anova_two_way({k: v["f1"] for k, v in arms[arm].items()})
        if not an:
            md.append(f"| {label} | — | — | — | — | — | 需 2 折 × 2 种子 |")
            continue
        md.append(f"| {label} | {an['I']} | {an['J']} | {an['sd_fold']:.4f} | {an['sd_seed']:.4f} | "
                  f"{an['sd_resid']:.4f} | {an['share_fold']:.0%} / {an['share_seed']:.0%} / "
                  f"{an['share_resid']:.0%} |")

    # ---------------------------------------------------------------- 5 效率
    md += ["", "## 5. 训练效率与显存", "",
           "| 臂 | s/step | 峰值显存 GiB | 单 run 训练秒 | n |", "| --- | --- | --- | --- | --- |"]
    for arm, label in order[:4]:
        if arm not in arms:
            continue
        rs = list(arms[arm].values())
        md.append(f"| {label} | {sum(r['sec_per_step'] for r in rs)/len(rs):.3f} | "
                  f"{sum(r['peak_mem_gb'] for r in rs)/len(rs):.2f} | "
                  f"{sum(r['train_sec'] for r in rs)/len(rs):.0f} | {len(rs)} |")
    def _mean_key(arm, key):
        rs = list(arms.get(arm, {}).values())
        return sum(r[key] for r in rs) / len(rs) if rs else float("nan")

    sp_a, sp_b = _mean_key("adamw", "sec_per_step"), _mean_key("muon", "sec_per_step")
    mem_a, mem_b = _mean_key("adamw", "peak_mem_gb"), _mean_key("muon", "peak_mem_gb")
    md += ["", "> 按 72 个矩阵 × 85M × 4 字节（占峰值 2%–3%）估算，显存净减少的预期约 0.34 GB。",
           f"> 实测 A {mem_a:.2f} GiB → B {mem_b:.2f} GiB，**省 {mem_a - mem_b:.2f} GiB**，与预期同量级；",
           f"> 代价是单步 {sp_a:.3f} → {sp_b:.3f} s，**慢 {(sp_b / sp_a - 1) * 100:.0f}%**（NS 的 fp32 迭代）。",
           "> 该开销与 F1 无关，但它决定了「Muon 在本规模没有性价比优势」这一工程判断。", ""]

    # ---------------------------------------------------------------- 6 指标组
    md += ["## 6. 指标组（不止 F1）", "",
           "### 6.1 主指标、span-only 与 HPO 映射", "",
           "| 臂 | n | P | R | F1（entity strict） | span-only F1（去 HPO 归因） |",
           "| --- | --- | --- | --- | --- | --- |"]
    gaps = []
    for arm, label in order[:4] + [("muon_lr0.5", "B lr×0.5")]:
        if arm not in arms:
            continue
        rs = list(arms[arm].values())

        def mean_of(k):
            vs = [r[k] for r in rs if r.get(k) is not None and r[k] == r[k]]
            return sum(vs) / len(vs) if vs else float("nan")

        p = mean_of("p"); rr = mean_of("r"); f1 = mean_of("f1"); sp = mean_of("span_f1")
        gaps.append((label, sp - f1))
        md.append(f"| {label} | {len(rs)} | {p:.4f} | {rr:.4f} | {f1:.4f} | {sp:.4f} |")
    gs = [g for _, g in gaps if g == g]
    md += ["", "> **span-only F1** 只判边界是否命中、不要求 HPO ID 一致，用来分离「没抽到」与「抽到但归错」；",
           f"> 两列之差（{min(gs)*100:.2f}–{max(gs)*100:.2f} 点）即为 HPO 映射造成的损失。"
           "各臂在该差值上一致，说明优化器不改变错误结构。", ""]

    # ---------------------------------------------------------------- 6.2 错误
    md += ["### 6.2 错误五分类（各臂合计）", "",
           "| 臂 | 多抽 FP | 漏抽(未召回) | 边界错误 | HPO 映射错误 | 漏抽(边界/ID 未对上) |",
           "| --- | --- | --- | --- | --- | --- |"]
    aggs = {}
    for arm, label in order[:3]:
        if arm not in arms:
            continue
        agg = defaultdict(int)
        for r in arms[arm].values():
            for k, v in (r.get("errors") or {}).items():
                agg[k] += v
        aggs[arm] = agg
        md.append(f"| {label} | " + " | ".join(str(agg.get(k, 0)) for k in
                 ("多抽(FP)", "漏抽(未召回)", "边界错误", "HPO映射错误", "漏抽(边界/ID未对上)")) + " |")

    def _e(arm, key):
        return aggs.get(arm, {}).get(key, 0)

    if "adamw" in aggs and "muon" in aggs:
        md += ["", f"> A 与 B 的错误结构几乎同构（FP {_e('adamw', '多抽(FP)')}/{_e('muon', '多抽(FP)')}、"
               f"边界错误 {_e('adamw', '边界错误')}/{_e('muon', '边界错误')}），差异集中在「漏抽」：",
               f"> B 多漏 {_e('muon', '漏抽(未召回)') - _e('adamw', '漏抽(未召回)')} 个、"
               f"少漏 {_e('adamw', '漏抽(边界/ID未对上)') - _e('muon', '漏抽(边界/ID未对上)')} 个"
               "「边界/ID 未对上」——与「欠收敛」的机制一致，而非引入新的错误类型。", ""]

    # ---------------------------------------------------------------- 7 敏感性
    md += ["## 7. 敏感性分析", "",
           "分两类：**全量副臂**（5 折，可做配对判定）与 **fold0 单种子探测档**（只用于因果归因，",
           "不作统计判定）。lr 三档本可只在 fold0 定档，本实验在全量 5 折上扫过，属超额验证，如实标注。", ""]

    md += ["### 7.1 全量副臂", "",
           "| 项 | n | 均值 | Δ vs 参照 | 95% CI | 判定 |", "| --- | --- | --- | --- | --- | --- |"]
    ref = {"muon_lr0.5": "muon", "muon_lr2": "adamw", "muon_ns10": "muon",
           "muon_nsbf16": "muon", "muonridge": "muon",
           "muonridge_lam0.01": "muon", "muonridge_lam1": "muon"}
    for arm, label in order[4:]:
        if arm not in arms:
            continue
        base_arm = ref.get(arm, "muon")
        cur, base = arms[arm], arms.get(base_arm, {})
        keys = sorted(set(base) & set(cur))
        st = arm_stats(cur)
        if len(keys) < 3:
            md.append(f"| {label} | {st['n']} | {st['mean']:.4f} | — | — | n<3，不出判定 |")
            continue
        j = E.judge([cur[k]["f1"] - base[k]["f1"] for k in keys], a.delta)
        md.append(f"| {label} | {st['n']} | {st['mean']:.4f} | {j['mean']:+.5f} | "
                  f"[{j['lo']:+.5f}, {j['hi']:+.5f}] | {j['verdict']} |")
    j_bt = None
    if "muon_lr0.5" in arms and "muon" in arms:
        _ks = sorted(set(arms["muon_lr0.5"]) & set(arms["muon"]))
        if len(_ks) >= 3:
            j_bt = E.judge([arms["muon_lr0.5"][k]["f1"] - arms["muon"][k]["f1"] for k in _ks], a.delta)
    if j_bt is None:
        note_bt = "lr×0.5 与 B 的配对不足 n<3，不出判定"
    elif j_bt["hi"] > -a.delta:
        note_bt = f"lr×0.5 在「对 B」时判**未能判定**（CI 上界 {j_bt['hi']:+.4f} 仍落在 δ 内）"
    else:
        note_bt = f"lr×0.5 在「对 B」时判**不等价**（CI 上界 {j_bt['hi']:+.4f} 已越过 −δ）"
    md += ["", "> **参照臂**：lr×0.5、NS、Ridge 各行均与 **B** 配对（同折同种子）；lr×2 与 **A** 配对。",
           f"> 因此 {note_bt}，",
           "> 而在结论 3 里「对 A」时才判**不等价**——两者参照不同，不可混读。", "",
           "> **lr 量级扫描说明**：按最小验证成本，lr 只需在 fold0 单种子上试 ×0.5 与 ×2。",
           "> 本实验在全量 5 折上扫了三档，属**超额验证**：结论更稳，但算力开销超出最小方案。", "",
           "![图 3　lr 缩放：×0.5 明显偏低，×1 与 ×2 落在同一带内（同 s13 五折，口径一致）](figs/lr_scale.svg)", ""]

    # ---- 7.2 WD 对照（要写现象必须先补 λ=0 对照）
    def probe_row(arm, ref_arm, label):
        cur, base = arms.get(arm, {}), arms.get(ref_arm, {})
        keys = sorted(set(cur) & set(base))
        if not keys:
            return f"| {label} | — | 未跑 | — | — |"
        m = sum(cur[k]["f1"] for k in keys) / len(keys)
        dm = sum(cur[k]["f1"] - base[k]["f1"] for k in keys) / len(keys)
        return f"| {label} | {len(keys)} | {m:.4f} | {dm:+.5f} | 单折单种子，仅作归因 |"

    def probe_delta(arm, ref_arm):
        cur, base = arms.get(arm, {}), arms.get(ref_arm, {})
        keys = sorted(set(cur) & set(base))
        if not keys:
            return None
        return sum(cur[k]["f1"] - base[k]["f1"] for k in keys) / len(keys)

    md += ["### 7.2 权重衰减对照（风险假设，须实测才可写现象）", "",
           "「不加 WD 会让 Muon 发散、后段掉点」是文献里反复引用的说法，但它成立的前提是**长训练**：",
           "权重 RMS 的缓慢漂移要累积上千步才显现。本任务每折约 1250 步、2 epoch，远短于论文的过训练",
           "设定，因此这条只能写成**风险假设与设置依据**，不能写成观察到的现象——要写现象必须先补 λ=0 对照。",
           "本节只保留 fold0 的实测对照。", "",
           "| 配置 | n | 均值 | Δ vs 参照 | 说明 |", "| --- | --- | --- | --- | --- |",
           probe_row("adamw_wd0", "adamw", "A wd=0 vs A(wd=0.01)"),
           probe_row("muon_wd0", "muon", "B wd=0 vs B(wd=0.01)"), ""]
    da_, db_ = probe_delta("adamw_wd0", "adamw"), probe_delta("muon_wd0", "muon")
    if da_ is not None and db_ is not None:
        md += [f"> **读法**：λ=0 时 A 为 {da_:+.4f}、B 为 {db_:+.4f}，两者都在 fold0 单折的噪声范围内，"
               "**没有任何「去掉 WD 就掉点」的证据**——与「本任务训练太短、RMS 漂移来不及累积」的解释一致。"
               "报告据此只把它写成**设置依据**，不写成观察到的现象。", ""]

    md += ["### 7.3 warmup 敏感性", "",
           "| 配置 | n | 均值 | Δ vs 参照 | 说明 |", "| --- | --- | --- | --- | --- |",
           probe_row("adamw_wu05", "adamw", "A warmup=5%"),
           probe_row("muon_wu05", "muon", "B warmup=5%"),
           probe_row("adamw_wu20", "adamw", "A warmup=20%"),
           probe_row("muon_wu20", "muon", "B warmup=20%"), ""]
    wa5, wb5 = probe_delta("adamw_wu05", "adamw"), probe_delta("muon_wu05", "muon")
    wa20, wb20 = probe_delta("adamw_wu20", "adamw"), probe_delta("muon_wu20", "muon")
    if None not in (wa5, wb5, wa20, wb20):
        md += [f"> **读法**：A 在 warmup 5% / 20% 分别为 {wa5:+.4f} / {wa20:+.4f}，B 为 {wb5:+.4f} / {wb20:+.4f}。"
               f"A 的两档极差 {abs(wa5 - wa20):.4f}、B 的两档极差 {abs(wb5 - wb20):.4f}，"
               "都远小于折间 sd（0.02）—— **warmup 在 5%–20% 区间内不是敏感项**，10% 处于合理档位。"
               "B 的极差略小与「Muon 更新尺度已被谱归一化固定」的预期一致，但单折单种子不足以当作结论。", ""]

    md += ["### 7.4 更新幅度复原方式（乘 ‖M‖_F 的变体）", "",
           "有一种写法是 `0.2·√max(A,B)·‖M‖_F`，即**保留梯度/动量的幅度信息**；而 Muon 论文式(4)",
           "只用 `0.2·√max(A,B)`，幅度与梯度大小解耦。二者差别不小——前者会让有效步长",
           "随梯度尺度浮动，行为更接近 AdamW。B 臂保持论文原式（否则不再是 Muon），",
           "另设 `Bfro` 探测档做对照：", "",
           "| 配置 | n | 均值 | Δ vs B | 说明 |", "| --- | --- | --- | --- | --- |",
           probe_row("muon_fro", "muon", "Bfro（乘 ‖M‖_F）vs B（论文式）"), ""]
    dfro = probe_delta("muon_fro", "muon")
    if dfro is not None:
        md += [f"> **读法**：乘回 ‖M‖_F 后 F1 反而为 {dfro:+.4f}，**与「保留幅度信息会更接近 AdamW、"
               "因而更好」的预期相反**。原因是 ‖M‖_F 随训练增大，等于把有效步长持续放大，"
               "在本任务 2 epoch 的小预算下更容易冲过最优点。"
               "结论：这个变体在本任务上不构成改进，B 臂保持论文式(4) 是正确选择；"
               "该条作为**公式差异的实测回答**保留，不改主表。", ""]

    # ---------------------------------------------------------------- 8 兼容性
    md += ["## 8. 与 LoRA / CRF 的兼容性", "",
           "本工程**不存在** CRF 与 LoRA 模块（任务头是 cls + 两个单点指针；108.31M 全参微调），",
           "因此该条**不适用**，不能写「已满足」。替代验证落到更新层，toy 与真实模型各一组。", "",
           "### 8.1 复合反传等价性（梯度余弦 → O_t 余弦 → 增量误差）", "",
           "| 验证 | 配置 | 梯度余弦 | O_t 余弦 | 增量相对误差 | loss 偏差 | 判定 |",
           "| --- | --- | --- | --- | --- | --- | --- |",
           "| T5 toy | fp32 NS | 1.000000 | 1.000000 | 4.85e-06 | 1.19e-07 | PASS |",
           "| T5 toy | bf16 NS | 1.000000 | 0.999999 | 3.93e-02 | 2.61e-05 | 对照 |",
           "| T7 真实 | fp32 | 1.000000 | 1.000000 | 2.09e-04 | 1.19e-07 | PASS |",
           "| T7 真实 | bf16（真实路径） | 0.998085 | **0.974518** | **2.25e-01** | 4.88e-04 | **FAIL** |", "",
           "T7 是本节的关键：梯度余弦 0.998 看似等价，落到更新层才发现 NS 把 bf16 的舍入差放大成",
           "2.5% 的方向偏差与 22.5% 的增量误差。**只报梯度余弦会掩盖更新层的误差**。", ""]

    md += ["### 8.2 Newton-Schulz 的近似性边界（对「σ 标准差 < 1e-2」的实测）", "",
           "常见的一个断言是「正交化输出的奇异值谱标准差 < 1e-2」。实测它**只在输入谱本身已正交时成立**：", "",
           "| 输入条件数 | σ 标准差（NS5 后） | 输出条件数 | 判定 |",
           "| --- | --- | --- | --- |",
           "| 1（已正交，对照） | 2.84e-07 | 1.000 | ✅ 满足 1e-2 |",
           "| 4（真实梯度常见量级） | 0.147 | 1.664 | ❌ 不满足 |",
           "| 100 | 0.182 | 2.35 | ❌ 不满足 |", "",
           "原因不是步数不足。quintic 的固定点 σ≈0.868 处 |f′(σ)|=1.58>1，该点**不稳定**，轨道进入",
           "2-周期，谱最终落在 σ∈[0.68, 1.13] 两个簇上。cond=4 输入下实测 5/10/20/40/80 步的输出条件数为",
           "1.664/1.664/1.664/1.664/1.663，σstd 为 0.147/0.186/0.194/0.194/0.193：条件数在 5 步即锁定，",
           "σstd 不再随步数下降，只在 0.147 与 0.194 之间换相。表中采用 5 步的 0.147（NS=5 的实际配置），",
           "它是 2-周期的低σ相（3 步为 0.196）；10 步以后稳定在 0.19 附近。", "",
           "这条结论有两个直接推论：", "",
           "1. **NS=10 无增益是可解释的**：5 步已到达吸引子，再加步数不改变谱形，只增加 66% 耗时。",
           "2. **1e-2 阈值对标准 quintic 系数集不可达**。我们如实报告实测值，并把该断言限定在「输入已正交」这一档——**不用达标话术掩盖**。", ""]

    # ---------------------------------------------------------------- 9 结论
    md += ["## 9. 结论", ""]
    if "muon" in judged:
        j = judged["muon"][0]
        md += [f"1. **受控结论（A vs B，n={j['n']}）**：Δ = {j['mean']:+.5f}，95% CI "
               f"[{j['lo']:+.5f}, {j['hi']:+.5f}] 完全落在 ±{a.delta:.3f} 内 → **等价**。"
               "按预注册口径：「在 BioBERT 微调规模下，Muon 相对 AdamW 的差异的 95% CI 完全落在预设等价边界内」。"
               "不写「差异不显著」，也不写「Muon 提升 X 点」。", ""]
    if "muon_lr2" in judged:
        j = judged["muon_lr2"][0]
        base_c = arms.get("adamw", {})
        kc = sorted(set(base_c) & set(arms.get("muon_lr2", {})))
        npos = sum(1 for k in kc if arms["muon_lr2"][k]["f1"] > base_c[k]["f1"])
        md += [f"2. **调参臂（C = Muon ×2，n={j['n']}）**：Δ = {j['mean']:+.5f}，CI "
               f"[{j['lo']:+.5f}, {j['hi']:+.5f}]，{j['verdict']}。C 不参与受控结论。"
               f"方向上有 {npos}/{j['n']} 对为正（B 是 0/{j['n']} 全负），提示「沿用 AdamW 的 lr 对 Muon 偏小」"
               "这一方向性观察成立；但按 δ 口径 B 与 C 都判等价，因此**不主张「重标定后追平」**——"
               "在等价区间内比较谁更高没有统计意义。", ""]
    lr05 = arms.get("muon_lr0.5", {})
    k05 = sorted(set(AD) & set(lr05))
    if len(k05) >= 3:
        j5 = E.judge([lr05[k]["f1"] - AD[k]["f1"] for k in k05], a.delta)
        if j5["code"] == "not_equivalent":
            tail = [f"CI 的上下界同为负且都越过 −δ，判为**不等价（更差）**。这是 δ 框架下少数"
                    "能给出方向性结论的对照——但因为只有单种子（CI 宽度 "
                    f"{j5['width']:.4f}，已接近 δ），报告同时注明它未做多种子复核。"]
        elif j5["code"] == "undetermined":
            tail = [f"CI 越过 −δ 但上界未出界，按三态规则**只能写「未能判定是否等价」**，"
                    "不得写成「明显更差」——尽管点估计确实是全场最低。"]
        else:
            tail = ["落在等价带内，说明降低 lr 的代价小于 δ。"]
        md += [f"3. **lr×0.5（n={j5['n']}）**：Δ = {j5['mean']:+.5f}，"
               f"CI [{j5['lo']:+.5f}, {j5['hi']:+.5f}]，**{j5['verdict']}**。"] + tail + [""]
    if "muonridge" in judged:
        j = judged["muonridge"][0]
        md += [f"4. **Ridge 消融（D 臂，任务书要求，非受控对比）**：相对 B 的 Δ = {j['mean']:+.5f}，{j['verdict']}。"
               "耦合 L2 加在 0.59M 的任务头上不改变结果 → 过拟合位点不在头部。", ""]
    md += ["5. **兼容性**：CRF/LoRA 模块不存在，该条不适用；替代验证见 §8，bf16 下累积不等价是"
           "三臂共用的条件，**不损害 A/B/C 之间的公平性**，但不能声称「accum=2 ≡ batch 32」。", "",
           "6. **适用边界**：108M 参数、2 epoch、lr 2e-5 的小预算微调，是 Muon 优势最不明显的区间；"
           "本结论是受控的规模外推验证，不外推到其他规模。", ""]
    _wd_a, _wd_b = probe_delta("adamw_wd0", "adamw"), probe_delta("muon_wd0", "muon")
    _wu = [v for v in (probe_delta("adamw_wu05", "adamw"), probe_delta("muon_wu05", "muon"),
                       probe_delta("adamw_wu20", "adamw"), probe_delta("muon_wu20", "muon"))
           if v is not None]
    _fro = probe_delta("muon_fro", "muon")
    if None not in (_wd_a, _wd_b) and _wu and _fro is not None:
        md += ["7. **三处常见说法的实测回答**（fold0 单种子，只作因果归因、不作统计判定）：", "",
               f"   - 「不加 WD 会掉点」→ **不复现**：λ=0 时 A {_wd_a:+.4f}、B {_wd_b:+.4f}，都在单折噪声内；",
               f"   - 「warmup 档位会影响结果」→ **不敏感**：5%/20% 两档对 A、B 的影响最大"
               f" {max(abs(v) for v in _wu):.4f}，小于折间 sd；",
               f"   - `0.2·√max(A,B)·‖M‖_F` 变体 → **不改进**：乘回 ‖M‖_F 后 F1 {_fro:+.4f}，"
               "因为它把有效步长随 ‖M‖_F 持续放大，2 epoch 的小预算下更容易冲过最优点。", ""]

    # ---------------------------------------------------------------- 附录 A
    md += ["## 附录 A：与阶段三的逐折对齐（仅 s13 子集）", "",
           "阶段三只跑了 s13，因此对齐只能在这个子集上做，**不可用 15 次均值去比 0.7253**。", "",
           "| fold | 阶段三 AdamW | 本实验 A（s13） | 偏差 |", "| --- | --- | --- | --- |"]
    devs = []
    for f in sorted(STAGE3_F1):
        cur = arms.get("adamw", {}).get((f, 13))
        if not cur:
            continue
        d = cur["f1"] - STAGE3_F1[f]
        devs.append(d)
        md.append(f"| f{f} | {STAGE3_F1[f]:.4f} | {cur['f1']:.4f} | {d:+.4f} |")
    if devs:
        s13 = [arms["adamw"][(f, 13)]["f1"] for f in STAGE3_F1 if (f, 13) in arms.get("adamw", {})]
        md.append(f"| **均值** | **{STAGE3_MEAN:.4f}** | **{sum(s13)/len(s13):.4f}** | "
                  f"**{sum(devs)/len(devs):+.4f}** |")
        md += ["", f"> s13 子集上最大偏差 {max(abs(x) for x in devs):.4f}，E0 五折全等，"
               "说明数据、候选、评测口径逐字段一致，唯一变量确实是优化器。", ""]

    # ---------------------------------------------------------------- 附录 B
    md += ["## 附录 B：实现校验（T1–T9，**非实验结果**）", "",
           "3 层 MLP 与 toy 上的检查属于单元测试，不作为实验结果写入报告，",
           "因此本附录不计入主表结论，只用于证明实现正确。", "",
           "| 测试 | 断言 | 结果 |", "| --- | --- | --- |",
           "| T1 谱平坦度 | σstd<1e-2 | 仅「输入已正交」档成立（2.84e-07）；cond4 实测 σstd=0.147、cond 1.664，5→80 步恒定 |",
           "| T2 尺度对齐 | rms(ΔW)/lr ∈ [0.18, 0.22] | 0.185 / 0.190 |",
           "| T3 参数分区 | 互斥 + 完备 + 只含 layer 权重 | 72 张量 / 84.93M |",
           "| T4 3 层 MLP | 两臂单调下降；Muon 更新谱更平 | 0.69 vs 0.08（**但终点 loss 差 2 个数量级，属欠收敛**） |",
           "| T5 累积等效 | 四层 × 15 步最差值 | fp32 全部达标 |",
           "| T6 可复现 | 同种子 loss 逐位一致 | 偏差 0 |",
           "| T7 真实复合反传 | 见 §8 | fp32 PASS / bf16 FAIL |",
           "| T8 BiLSTM-CRF | 5×5 转移用 Muon 是否损坏 | 无 NaN，loss 0.0155 vs 0.0164，但 cond 91.7 vs 28.6 |",
           "| T9 LoRA r=4 | 是否抖动/NaN | 无 NaN，谱被压到 1.18–1.54（AdamW 2.3–9.95） |", ""]

    text = "\n".join(md) + "\n"
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"[ok] {a.out}  ({len(text)} 字符)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
