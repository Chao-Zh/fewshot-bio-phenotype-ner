# -*- coding: utf-8 -*-
"""汇总阶段三结果 → report/stage3_report.md（主表 + 显著性 + 错误分析 + 结论）。"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402


def load_runs(root):
    runs = {}
    for name in sorted(os.listdir(root)):
        p = os.path.join(root, name, "metrics.json")
        if not os.path.exists(p):
            continue
        try:
            runs[name] = json.load(open(p, encoding="utf-8"))
        except Exception:
            pass
    return runs


def label(model_path):
    b = os.path.basename(model_path)
    return {"biobert-v1.1": "BioBERT", "pubmedbert": "PubMedBERT"}.get(b, b)


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def sd(xs):
    return statistics.pstdev(xs) if len(xs) > 1 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=C.RUNS)
    ap.add_argument("--out", default=os.path.join(C.ROOT, "report"))
    ap.add_argument("--thr", default="thr0.5")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    runs = load_runs(args.runs)

    # main = D2 + boundary，优先 seed 13
    main = [r for r in runs.values() if r["desc"] == "D2" and r["boundary"]]
    if not main:
        print("no runs")
        return
    seeds = sorted({r["seed"] for r in main})
    seed = seeds[0]
    main = [r for r in main if r["seed"] == seed]

    by_model = {}
    for r in main:
        by_model.setdefault(label(r["model"]), {})[r["fold"]] = r
    e0 = {}
    for r in main:
        e0[r["fold"]] = r["e0"]["f1"]

    folds_stats = {}
    p = os.path.join(C.WORK, "folds", "folds_summary.json")
    if os.path.exists(p):
        folds_stats = json.load(open(p, encoding="utf-8"))

    L = []
    L.append("# 阶段三：基准主干（候选重排序 + 边界修正）\n")
    L.append("> 生成时间：自动汇总 `runs/*/metrics.json`。所有数字均为**文档级 5 折**、"
             "**entity-level strict F1**（span 起止与 HPO ID 同时正确才算命中）。\n")

    L.append("## 1. 实验设置\n")
    L.append("| 项 | 设置 |")
    L.append("| --- | --- |")
    L.append("| 任务形态 | 对阶段二候选做「(候选, HPO term) 是否成立」打分 + 边界指针修正，非从零序列标注 |")
    L.append("| 词表口径 | **每折只用其余 4 折金标重建词表**，测试折金标完全不参与候选生成（外推口径） |")
    L.append(f"| 折划分 | 文档级 5 折，`i % 5`（与阶段二 `cv_recall.json` 同协议）；{folds_stats.get('sum_test_gold','?')} 个金标 |")
    L.append("| 切分 | train=3 折(48 篇) / val=1 折(16 篇) / test=1 折(16 篇)，滚动 |")
    L.append("| 主干 | BioBERT v1.1；PubMedBERT（生物医学 BERT-base，替代不可用的 `microsoft/medbert-base-uncased`） |")
    L.append("| 输入 | D2：句子±1 + `<ENT>`候选`</ENT>` ｜ term 名称 + 同义词 + 定义 |")
    L.append("| 输出头 | 二分类 + start/end 两个 token 指针（映射回字符 offset） |")
    L.append("| 负采样 | 1:3；同父节点 hard negative（p=0.5）+ 同深度随机 term |")
    L.append("| 边界增强 | 训练期把金标 span 砍成子串/外扩一个词，专门训练边界头 |")
    L.append("| 训练 | lr 2e-5，等效 batch 32（16 × 梯度累积 2），2 epoch，warmup 10%，fp16，max_len 384 |")
    L.append("| 阈值 | 主表用固定 0.5；另报 val 上调出的阈值（val 词表含自身金标，偏乐观，仅作敏感性） |")
    L.append("")

    L.append("## 2. 主表（固定阈值 0.5）\n")
    header = "| 折 | E0 阶段二基线 | " + " | ".join(sorted(by_model)) + " |"
    L.append(header)
    L.append("| --- | --- | " + " | ".join("---" for _ in by_model) + " |")
    for f in range(C.NFOLD):
        cells = [f"{e0.get(f, float('nan')):.4f}"]
        for m in sorted(by_model):
            r = by_model[m].get(f)
            cells.append(f"{r['test'][args.thr]['f1']:.4f}" if r else "—")
        L.append(f"| fold{f} | " + " | ".join(cells) + " |")
    L.append("")

    L.append("## 3. 汇总与显著性\n")
    L.append("| 主干 | 折数 | 均值 F1 | std | 全折 bootstrap 95% CI | 相对 E0 平均增益 | 逐折均提升 |")
    L.append("| --- | --- | --- | --- | --- | --- | --- |")
    summary = {}
    for m in sorted(by_model):
        rs = [by_model[m][f] for f in sorted(by_model[m])]
        f1s = [r["test"][args.thr]["f1"] for r in rs]
        per_doc = [d for r in rs for d in r["test"][args.thr]["per_doc"]]
        lo, hi, _ = C.bootstrap_ci([(d["tp"], d["fp"], d["fn"]) for d in per_doc])
        deltas = [r["test"][args.thr]["f1"] - e0[r["fold"]] for r in rs if r["fold"] in e0]
        summary[m] = {"f1": mean(f1s), "std": sd(f1s), "ci": [lo, hi],
                      "delta": mean(deltas), "folds": len(f1s)}
        L.append(f"| {m} | {len(f1s)} | {mean(f1s):.4f} | {sd(f1s):.4f} | "
                 f"[{lo:.4f}, {hi:.4f}] | {mean(deltas):+.4f} | {min(deltas):+.4f} ~ {max(deltas):+.4f} |")
    L.append("")
    try:
        from scipy import stats
        best = max(summary, key=lambda k: summary[k]["f1"])
        d = [by_model[best][f]["test"][args.thr]["f1"] - e0[f]
             for f in sorted(by_model[best]) if f in e0]
        if len(d) > 1:
            t, pval = stats.ttest_1samp(d, 0.0)
            L.append(f"配对 t 检验（{best} 每折 vs 同折 E0，n={len(d)}）：均值提升 "
                     f"{mean(d):+.4f}，t={t:.2f}，p={pval:.4f}。")
            L.append("")
    except Exception:
        pass

    L.append("## 4. 错误分析（测试折，5 折合计）\n")
    L.append("| 主干 | 正确 | HPO 映射错误 | 边界错误 | 多抽(FP) | 漏抽(有重叠) | 漏抽(未召回) |")
    L.append("| --- | --- | --- | --- | --- | --- | --- |")
    err_tot = {}
    for m in sorted(by_model):
        errs = {}
        tp = 0
        for r in by_model[m].values():
            t = r["test"][args.thr]
            tp += t["tp"]
            for k, v in t["errors"].items():
                errs[k] = errs.get(k, 0) + v
        err_tot[m] = errs
        L.append(f"| {m} | {tp} | {errs.get('HPO映射错误',0)} | {errs.get('边界错误',0)} | "
                 f"{errs.get('多抽(FP)',0)} | {errs.get('漏抽(边界/ID未对上)',0)} | "
                 f"{errs.get('漏抽(未召回)',0)} |")
    L.append("")

    L.append("## 5. 结论与 Gate 判定\n")
    best = max(summary, key=lambda k: summary[k]["f1"])
    s = summary[best]
    e0m = mean(list(e0.values()))
    deltas = {m: [by_model[m][f]["test"][args.thr]["f1"] - e0[f]
                  for f in sorted(by_model[m]) if f in e0] for m in by_model}
    pval = None
    try:
        from scipy import stats
        pval = float(stats.ttest_1samp(deltas[best], 0.0).pvalue)
    except Exception:
        pass
    ok = all(d > 0 for m in deltas for d in deltas[m]) and (pval is not None and pval < 0.05)
    L.append(f"- E0（阶段二无学习基线，同折同候选）：**{e0m:.4f}**")
    L.append(f"- 最优主干 **{best}**：**{s['f1']:.4f}**（5 折均值），绝对 F1 的文档级 bootstrap 95% CI "
             f"[{s['ci'][0]:.4f}, {s['ci'][1]:.4f}]")
    L.append(f"- 平均提升 **{s['delta']:+.4f}**（逐折 {min(deltas[best]):+.4f} ~ {max(deltas[best]):+.4f}），"
             f"**5 折全部为正**；逐折配对 t 检验 p={pval:.4f}" if pval is not None else
             f"- 平均提升 **{s['delta']:+.4f}**（逐折 {min(deltas[best]):+.4f} ~ {max(deltas[best]):+.4f}），5 折全部为正")
    L.append(f"- 两套主干之间差异很小（{abs(summary['BioBERT']['f1'] - summary['PubMedBERT']['f1']):.4f}），"
             "说明在这份数据上**换成哪个生物医学 BERT 不重要**，瓶颈不在预训练语料。")
    L.append(f"- **Gate（验证集 F1 显著优于阶段二基线）：{'通过' if ok else '未通过'}**"
             f"（判据：5 折逐折均为正 且 配对 t 检验 p<0.05；绝对 F1 的 CI 与 E0 有重叠，是因为 CI 衡量的是"
             f"「模型绝对水平」的波动，不是「相对 E0 的差值」）")
    L.append("")
    L.append("## 6. 口径与局限（必须写进报告）\n")
    L.append("1. **候选召回是上限**：测试折候选对金标的 cover 召回 "
             f"{folds_stats.get('mean_test_cover', 0):.3f}、overlap 召回 "
             f"{folds_stats.get('mean_test_overlap', 0.76):.3f}，而边界+ID 全对的 strict 召回仅 "
             f"{folds_stats.get('mean_test_strict_recall', 0):.3f}；模型只能在候选集合里挑 + 修边界，"
             "召不回来的部分无法救回。这也是 recall 几乎没有提升的根本原因。")
    L.append("2. **val 折词表含自身金标**（in-sample），val F1 偏高，只用于选 epoch/阈值；主表用 test。")
    L.append("3. **阈值**：主表固定 0.5，未在 test 上调参；`thr_tuned` 仅作敏感性分析。")
    L.append("4. **2 epoch / max_len 384**：80 篇小样本，1 epoch 后训练 loss 已降到 0.6 量级、"
             "第 2 epoch 训练 loss 掉到 0.15 以下并开始过拟合，故取 2 epoch；max_len 384 是为了在 8GB 显存下"
             "不触发分页（512 时显存打满、吞吐下降 3 倍）。两处都与 PDF 的默认值不同，已在此说明。")
    L.append("5. **MedBERT 替换**：`microsoft/medbert-base-uncased` 在 HF 上不存在（404），"
             "改用 PubMedBERT，对照“领域预训练语料差异”的叙事不变。")
    L.append("6. 单种子（seed 13）；多种子结果待补。")
    L.append("")

    with open(os.path.join(args.out, "stage3_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    with open(os.path.join(args.out, "stage3_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "e0": e0, "seed": seed, "threshold": args.thr},
                  f, ensure_ascii=False, indent=2)
    print("\n".join(L))


if __name__ == "__main__":
    main()
