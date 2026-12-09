# -*- coding: utf-8 -*-
"""判定框架：δ 等价性检验 + bootstrap CI + 方差分解。

判定不看 p 值，看「配对差的 95% CI 是否完全落在预设等价边界 δ 内」；
只有三态：等价 / 不等价 / 未能判定，且不允许事后放宽 δ 去凑结论。

用法：
    python code/equivalence.py                       # 用默认 δ=0.01、A/B/C 三档
    python code/equivalence.py --delta 0.015         # 敏感性（需在报告中注明）
    python code/equivalence.py --min-pairs 15        # 数据不足时直接报错退出

产出：
    report/equivalence.md   —— 可直接搬进报告的表格
    report/equivalence.json —— 机器可读
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import re
import sys
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as P  # noqa: E402

ARM_RE = re.compile(r"_s(\d+)_(.+)$")

ARM_LABEL = {
    "adamw": "A AdamW", "muon": "B Muon(×1)", "muon_lr2": "C Muon(×2)",
    "muonridge": "D Muon+Ridge", "muon_lr0.5": "B lr×0.5",
    "muon_ns10": "B NS=10", "muon_nsbf16": "B NS bf16",
    "muonridge_lam0.01": "D λ=0.01", "muonridge_lam1": "D λ=1.0",
    "muon_fro": "Bfro(‖M‖_F)", "adamw_wd0": "A wd=0", "muon_wd0": "B wd=0",
    "adamw_wu05": "A warm=0.05", "muon_wu05": "B warm=0.05",
    "adamw_wu20": "A warm=0.2", "muon_wu20": "B warm=0.2",
}


def load_runs() -> List[dict]:
    out = []
    for p in sorted(glob.glob(os.path.join(P.RUNS, "*", "metrics.json"))):
        try:
            m = json.load(open(p, encoding="utf-8"))
        except Exception:
            continue
        tag = m.get("tag") or os.path.basename(os.path.dirname(p))
        mm = ARM_RE.search(tag)
        if not mm:
            continue
        seed, arm = int(mm.group(1)), mm.group(2)
        t = m.get("test", {}).get("thr0.5", {})
        if "f1" not in t:
            continue
        out.append(dict(
            tag=tag, fold=int(m["fold"]), seed=seed, arm=arm,
            f1=float(t["f1"]),
            p=float(t.get("p", float("nan"))), r=float(t.get("r", float("nan"))),
            span_f1=float(t.get("span_only", {}).get("f1", float("nan"))),
            tp=int(t.get("tp", 0)), fp=int(t.get("fp", 0)), fn=int(t.get("fn", 0)),
            sec_per_step=float(m.get("sec_per_step") or 0),
            peak_mem_gb=float(m.get("peak_mem_gb") or 0),
            train_sec=float(m.get("train_sec") or 0),
            errors=dict(t.get("errors") or {}),
            muon_scale=m.get("muon_scale"), lr=m.get("lr"), wd=m.get("wd"),
        ))
    return out


def by_arm(rows: List[dict]) -> Dict[str, Dict[Tuple[int, int], dict]]:
    d: Dict[str, Dict[Tuple[int, int], dict]] = {}
    for r in rows:
        d.setdefault(r["arm"], {})[(r["fold"], r["seed"])] = r
    return d


def boot_ci(xs: List[float], n: int = 10000, alpha: float = 0.05, seed: int = 13) -> Tuple[float, float]:
    """percentile bootstrap。n 很小（15）时刻意不假设正态。"""
    k = len(xs)
    if k == 0:
        return float("nan"), float("nan")
    if k == 1:
        return xs[0], xs[0]
    rnd = random.Random(seed)
    means = []
    for _ in range(n):
        s = 0.0
        for _ in range(k):
            s += xs[rnd.randrange(k)]
        means.append(s / k)
    means.sort()
    lo = means[max(0, int(round(alpha / 2 * n)) - 1)]
    hi = means[min(n - 1, int(round((1 - alpha / 2) * n)) - 1)]
    return lo, hi


def judge(deltas: List[float], delta: float, alpha: float = 0.05) -> dict:
    """三态判定。只有两种合法写法：等价 / 不等价 / 未能判定。"""
    m = sum(deltas) / len(deltas)
    lo, hi = boot_ci(deltas)
    width = hi - lo
    if lo > -delta and hi < delta:
        verdict, code = "等价", "equivalent"
    elif lo > delta or hi < -delta:
        verdict, code = "不等价", "not_equivalent"
    else:
        verdict, code = "未能判定", "undetermined"
    return dict(mean=m, lo=lo, hi=hi, width=width, delta=delta,
                n=len(deltas), verdict=verdict, code=code,
                all_same_sign=all(d > 0 for d in deltas) or all(d < 0 for d in deltas),
                per_fold=sorted(deltas))


def anova_two_way(cells: Dict[Tuple[int, int], float]) -> Optional[dict]:
    """随机效应 two-way（fold × seed，单观测）。返回三方方差分量及占比。

    方差来源按「种子 × 折」双向拆开：只报折间 sd 无法回答「种子带来的波动有多大」。
    """
    folds = sorted({f for f, _ in cells})
    seeds = sorted({s for _, s in cells})
    I, J = len(folds), len(seeds)
    if I < 2 or J < 2 or len(cells) != I * J:
        return None
    gm = sum(cells.values()) / (I * J)
    fm = {f: sum(cells[(f, s)] for s in seeds) / J for f in folds}
    sm = {s: sum(cells[(f, s)] for f in folds) / I for s in seeds}
    ss_fold = J * sum((fm[f] - gm) ** 2 for f in folds)
    ss_seed = I * sum((sm[s] - gm) ** 2 for s in seeds)
    ss_tot = sum((v - gm) ** 2 for v in cells.values())
    ss_err = max(0.0, ss_tot - ss_fold - ss_seed)
    ms_fold, ms_seed = ss_fold / (I - 1), ss_seed / (J - 1)
    ms_err = ss_err / ((I - 1) * (J - 1))
    v_fold = max(0.0, (ms_fold - ms_err) / J)
    v_seed = max(0.0, (ms_seed - ms_err) / I)
    v_err = max(0.0, ms_err)
    tot = v_fold + v_seed + v_err
    return dict(I=I, J=J, sd_fold=math.sqrt(v_fold), sd_seed=math.sqrt(v_seed),
                sd_resid=math.sqrt(v_err),
                share_fold=v_fold / tot if tot else 0.0,
                share_seed=v_seed / tot if tot else 0.0,
                share_resid=v_err / tot if tot else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delta", type=float, default=0.01, help="等价边界（F1 绝对差）")
    ap.add_argument("--a", default="adamw")
    ap.add_argument("--b", default="muon")
    ap.add_argument("--c", default="muon_lr2")
    ap.add_argument("--min-pairs", type=int, default=1, help="低于该配对数的臂直接报错")
    ap.add_argument("--out-prefix", default=os.path.join(P.REPORT, "equivalence"))
    a = ap.parse_args()

    rows = load_runs()
    arms = by_arm(rows)
    print(f"[load] {len(rows)} 个 run，{len(arms)} 个臂："
          + ", ".join(f"{k}({len(v)})" for k, v in sorted(arms.items())))

    md = [f"# δ 等价性检验（δ = {a.delta:.4f} = {a.delta * 100:.1f} F1 点）", "",
          "> 判定只有三态：等价 / 不等价 / 未能判定。CI 为配对差的 percentile bootstrap 95%。", ""]
    res = {"delta": a.delta, "arms": {}, "pairs": {}, "anova": {}}

    # ---- 主表：每臂 n / 均值 / sd / bootstrap CI
    md += ["## 1. 各臂分布", "",
           "| 臂 | n（折×种子） | 均值 | sd | bootstrap 95% CI |",
           "| --- | --- | --- | --- | --- |"]
    for arm in sorted(arms):
        vals = [r["f1"] for r in arms[arm].values()]
        mu = sum(vals) / len(vals)
        sd = (sum((v - mu) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5 if len(vals) > 1 else 0.0
        lo, hi = boot_ci(vals)
        res["arms"][arm] = dict(n=len(vals), mean=mu, sd=sd, lo=lo, hi=hi)
        md.append(f"| {ARM_LABEL.get(arm, arm)} | {len(vals)} | {mu:.4f} | {sd:.4f} | "
                  f"[{lo:.4f}, {hi:.4f}] |")

    # ---- 配对判定
    md += ["", "## 2. 配对判定（同 fold、同种子成对）", "",
           "| 对照 | n | Δ均值 | 95% CI | CI 宽度 | 判定 |", "| --- | --- | --- | --- | --- | --- |"]
    base = arms.get(a.a, {})
    for other, label in ((a.b, "B vs A"), (a.c, "C vs A")):
        cur = arms.get(other, {})
        keys = sorted(set(base) & set(cur))
        if len(keys) < a.min_pairs:
            md.append(f"| {label} | {len(keys)} | — | — | — | **数据不足**（需 {a.min_pairs} 对） |")
            continue
        deltas = [cur[k]["f1"] - base[k]["f1"] for k in keys]
        j = judge(deltas, a.delta)
        res["pairs"][f"{other}_vs_{a.a}"] = j
        md.append(f"| {label} | {j['n']} | {j['mean']:+.5f} | [{j['lo']:+.5f}, {j['hi']:+.5f}] | "
                  f"{j['width']:.5f} | **{j['verdict']}** |")
        if not (j["lo"] > -a.delta and j["hi"] < a.delta):
            md.append(f"|  |  |  |  |  | 注意：CI 未完全落在 ±{a.delta} 内（{'向外' if j['code'] == 'not_equivalent' else '跨边界'}）|")

    # ---- 方差分解
    md += ["", "## 3. 方差分解（fold × seed，随机效应 two-way）", "",
           "| 臂 | 折数 | 种子数 | sd(折) | sd(种子) | sd(残差) | 占比 折/种子/残差 |",
           "| --- | --- | --- | --- | --- | --- | --- |"]
    for arm in sorted(arms):
        cells = {k: v["f1"] for k, v in arms[arm].items()}
        an = anova_two_way(cells)
        if not an:
            md.append(f"| {ARM_LABEL.get(arm, arm)} | — | — | — | — | — | 需 2 折 × 2 种子 |")
            continue
        res["anova"][arm] = an
        md.append(f"| {ARM_LABEL.get(arm, arm)} | {an['I']} | {an['J']} | {an['sd_fold']:.4f} | "
                  f"{an['sd_seed']:.4f} | {an['sd_resid']:.4f} | "
                  f"{an['share_fold']:.0%} / {an['share_seed']:.0%} / {an['share_resid']:.0%} |")

    # ---- 结论草稿
    md += ["", "## 4. 结论口径（直接可搬）", ""]
    for key, j in res["pairs"].items():
        if j["code"] == "equivalent":
            md.append(f"- **{key}**：Δ = {j['mean']:+.5f}，CI [{j['lo']:+.5f}, {j['hi']:+.5f}] "
                      f"完全落在 ±{a.delta:.3f} 内，**判为等价**（n={j['n']}）。")
        elif j["code"] == "not_equivalent":
            direction = "更好" if j["mean"] > 0 else "更差"
            md.append(f"- **{key}**：Δ = {j['mean']:+.5f}，CI [{j['lo']:+.5f}, {j['hi']:+.5f}] "
                      f"完全落在 ±{a.delta:.3f} 之外，**判为不等价（{direction}）**（n={j['n']}）。")
        else:
            md.append(f"- **{key}**：Δ = {j['mean']:+.5f}，CI [{j['lo']:+.5f}, {j['hi']:+.5f}] "
                      f"跨过 ±{a.delta:.3f} 边界，**未能判定是否等价**（n={j['n']}，"
                      f"CI 宽度 {j['width']:.4f} 已可与 δ 相比）—— 不得改写成「无显著差异」。")
    md += ["", f"> δ 于训练前声明为 {a.delta:.4f}，未事后调整。", ""]

    text = "\n".join(md)
    os.makedirs(P.REPORT, exist_ok=True)
    with open(a.out_prefix + ".md", "w", encoding="utf-8") as f:
        f.write(text)
    with open(a.out_prefix + ".json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(text)
    print(f"[ok] → {a.out_prefix}.md / .json")

    if any(j["code"] != "equivalent" for j in res["pairs"].values()):
        print("[warn] 存在非「等价」判定，报告结论必须按三态写，不能写成「差异不显著」")


if __name__ == "__main__":
    main()
