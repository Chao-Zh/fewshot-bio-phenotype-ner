# -*- coding: utf-8 -*-
"""阶段五实验编排：按预注册矩阵补跑消融，可断点续跑。"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paths as P  # noqa: E402

ARMS = {
    "s5_adamw": dict(variant="base", desc="D2", boundary=1),
    "e2_d0": dict(variant="base", desc="D0", boundary=1),
    "e2_d1": dict(variant="base", desc="D1", boundary=1),
    "e3_randomneg": dict(variant="e3", desc="D2", boundary=1),
    "e4_nobnd": dict(variant="base", desc="D2", boundary=0),
    "e7_filtered": dict(variant="e7", desc="D2", boundary=1),
    "e5_win510s128": dict(variant="e5_win510s128", desc="D2", boundary=1),
    "e5_win510s256": dict(variant="e5_win510s256", desc="D2", boundary=1),
    "e5_trunc": dict(variant="e5_trunc", desc="D2", boundary=1),
}


def build_tasks(arms, seeds, folds):
    tasks = []
    for arm in arms:
        cfg = ARMS[arm]
        for seed in seeds:
            for fold in folds:
                tag = f"f{fold}_biobert_{cfg['desc']}_s{seed}_{arm}"
                tasks.append(dict(arm=arm, seed=seed, fold=fold, tag=tag, **cfg))
    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[13, 7, 23])
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--dry-run", type=int, default=0)
    args = ap.parse_args()

    variants = {ARMS[a]["variant"] for a in args.arms if a in ARMS}
    for v in variants:
        p = os.path.join(P.DATA, v, "folds", "folds_stats.json")
        if not os.path.exists(p):
            raise SystemExit(f"缺折数据：{p}，请先运行 build_variants.py --variant {v}")

    tasks = build_tasks(args.arms, args.seeds, args.folds)
    todo = [t for t in tasks
            if not os.path.exists(os.path.join(P.RUNS, t["tag"], "metrics.json"))]
    print(f"[plan] {len(tasks)} tasks, {len(todo)} to run", flush=True)
    for i, t in enumerate(todo):
        cmd = [sys.executable, os.path.join(HERE, "train_stage5.py"),
               "--fold", str(t["fold"]), "--seed", str(t["seed"]),
               "--tag", t["tag"], "--variant", t["variant"], "--arm", t["arm"],
               "--desc", t["desc"], "--boundary", str(t["boundary"])]
        print(f"\n[{i+1}/{len(todo)}] {t['tag']} {time.strftime('%H:%M:%S')}", flush=True)
        if args.dry_run:
            print("  " + " ".join(cmd))
            continue
        r = subprocess.run(cmd, cwd=P.ROOT)
        if r.returncode != 0:
            print(f"[fail] {t['tag']} rc={r.returncode}", flush=True)
            return r.returncode
    print("[done] all requested runs complete", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
