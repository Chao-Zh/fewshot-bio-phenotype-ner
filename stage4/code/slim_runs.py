# -*- coding: utf-8 -*-
"""清理 runs/ 里的模型权重。

两条命令：
  python code/slim_runs.py                     # 只预演，打印清单与可回收空间
  python code/slim_runs.py --apply \
      --keep f4_biobert_D2_s13_adamw,f4_biobert_D2_s13_muon_lr2,f0_biobert_D2_s13_muon
                                               # 真正执行

行为（刻意保守）：
  1. 只动 runs/<tag>/best.pt 一个文件，metrics.json / train_log.csv / test_pred.jsonl
     全部保留 —— 报告与聚合脚本照常可重算；
  2. --keep 里的 run 不删，改用 --slim 只保留模型权重、丢掉优化器状态
     （best.pt 从 ~1.3 GB 降到 ~0.44 GB，加载方式不变，仍是 {"state": ...}）；
  3. 任何删除前都先打印完整路径清单，未加 --apply 一律不落地。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(HERE, "runs")

ARM_LABEL = {"adamw": "A AdamW", "muon": "B Muon", "muonridge": "C Muon+Ridge",
             "muon_lr0.5": "B lr×0.5", "muon_lr2": "B lr×2", "muon_ns10": "B NS=10",
             "muon_nsbf16": "B NS bf16", "muonridge_lam0.01": "C λ=0.01",
             "muonridge_lam1": "C λ=1.0"}


def arm_of(tag: str) -> str:
    return tag.split("_s13_")[-1]


def collect():
    out = []
    for mp in sorted(glob.glob(os.path.join(RUNS, "*", "metrics.json"))):
        d = os.path.dirname(mp)
        try:
            m = json.load(open(mp, encoding="utf-8"))
        except Exception:
            continue
        pt = os.path.join(d, "best.pt")
        out.append(dict(
            dir=d, tag=os.path.basename(d), fold=m.get("fold"),
            arm=arm_of(os.path.basename(d)),
            f1=m.get("test", {}).get("thr0.5", {}).get("f1"),
            mb=(os.path.getsize(pt) / 2 ** 20) if os.path.exists(pt) else 0.0,
            has_pt=os.path.exists(pt),
        ))
    out.sort(key=lambda r: (-(r["f1"] or 0)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", default="", help="逗号分隔的 run tag，保留权重")
    ap.add_argument("--apply", action="store_true", help="真正执行（默认只预演）")
    ap.add_argument("--slim", type=int, default=1, help="保留项是否剥掉优化器状态（默认 1）")
    a = ap.parse_args()

    rows = collect()
    keep = {x.strip() for x in a.keep.split(",") if x.strip()}
    unknown = keep - {r["tag"] for r in rows}
    if unknown:
        print(f"[warn] --keep 里有 {len(unknown)} 个 tag 不存在：{sorted(unknown)}")

    total = sum(r["mb"] for r in rows)
    print(f"{'run tag':<38}{'fold':>5}{'F1':>9}{'best.pt':>10}  处理")
    print("-" * 78)
    plan = []
    for r in rows:
        if not r["has_pt"]:
            act = "无权重"
        elif r["tag"] in keep:
            act = "保留（slim）" if a.slim else "保留"
        else:
            act = "删除 best.pt"
            plan.append(r)
        f1 = f"{r['f1']:.4f}" if isinstance(r["f1"], float) else "—"
        print(f"{r['tag']:<38}{str(r['fold']):>5}{f1:>9}{r['mb']:>9.0f}M  {act}")
    print("-" * 78)

    del_mb = sum(r["mb"] for r in plan)
    slim_mb = sum(max(0.0, r["mb"] - 433) for r in rows if r["tag"] in keep and r["has_pt"]) if a.slim else 0
    print(f"当前 best.pt 合计 {total/1024:.1f} GB；删除 {len(plan)} 个可回收 "
          f"{del_mb/1024:.1f} GB；slim 再省 {slim_mb/1024:.2f} GB；"
          f"处理后约 {(total - del_mb - slim_mb)/1024:.2f} GB")

    if not a.apply:
        print("\n[预演] 未做任何修改。确认后加 --apply 执行。")
        return 0

    freed = 0.0
    for r in plan:
        pt = os.path.join(r["dir"], "best.pt")
        if os.path.exists(pt):
            sz = os.path.getsize(pt)
            os.remove(pt)
            freed += sz / 2 ** 20
            print(f"[del] {pt}")
    if a.slim:
        try:
            import torch
        except Exception as e:
            print(f"[warn] 无法 import torch，跳过 slim：{e}")
            torch = None
        if torch is not None:
            for r in rows:
                if r["tag"] not in keep or not r["has_pt"]:
                    continue
                pt = os.path.join(r["dir"], "best.pt")
                blob = torch.load(pt, map_location="cpu", weights_only=False)
                if isinstance(blob, dict) and "opt" in blob:
                    before = os.path.getsize(pt) / 2 ** 20
                    blob.pop("opt", None)
                    torch.save(blob, pt)
                    after = os.path.getsize(pt) / 2 ** 20
                    print(f"[slim] {pt}  {before:.0f}M -> {after:.0f}M")
                else:
                    print(f"[skip] {pt} 已是纯权重")
    print(f"[done] 本次释放约 {freed/1024:.2f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
