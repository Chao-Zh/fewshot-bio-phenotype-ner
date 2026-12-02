# -*- coding: utf-8 -*-
"""阶段三编排：按优先级串行跑 (fold × 主干 × 种子) 矩阵，写入 runs/<tag>/metrics.json。"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

MODELS = {
    "biobert": os.path.join(C.ROOT, "models", "biobert-v1.1"),
    "pubmedbert": os.path.join(C.ROOT, "models", "pubmedbert"),
}


def tag_of(fold, model_key, desc, seed, boundary):
    b = "" if boundary else "_nobnd"
    return f"f{fold}_{model_key}_{desc}_s{seed}{b}"


def build_tasks(args):
    tasks = []
    seeds = args.seeds
    for seed in seeds:
        for fold in range(C.NFOLD):
            for model_key in args.models:
                tasks.append(dict(fold=fold, model_key=model_key, model=MODELS[model_key],
                                  desc=args.desc, seed=seed, boundary=args.boundary))
    if args.boundary_ablation:
        for fold in range(5):
            tasks.append(dict(fold=fold, model_key=args.models[0], model=MODELS[args.models[0]],
                              desc=args.desc, seed=seeds[0], boundary=0))
    for d in args.desc_ablation:
        for fold in range(5):
            tasks.append(dict(fold=fold, model_key=args.models[0], model=MODELS[args.models[0]],
                              desc=d, seed=seeds[0], boundary=args.boundary))
    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["biobert", "pubmedbert"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[13, 42, 2024])
    ap.add_argument("--desc", default="D2")
    ap.add_argument("--boundary", type=int, default=1)
    ap.add_argument("--boundary-ablation", type=int, default=0)
    ap.add_argument("--desc-ablation", nargs="*", default=[])
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--term-max", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--dry-run", type=int, default=0)
    args = ap.parse_args()

    py = sys.executable
    tasks = build_tasks(args)
    todo = []
    for t in tasks:
        tag = tag_of(t["fold"], t["model_key"], t["desc"], t["seed"], t["boundary"])
        t["tag"] = tag
        if os.path.exists(os.path.join(C.RUNS, tag, "metrics.json")):
            continue
        todo.append(t)
    print(f"[plan] {len(tasks)} tasks, {len(todo)} to run", flush=True)
    for i, t in enumerate(todo):
        if args.dry_run:
            print("  would run", t["tag"])
            continue
        cmd = [py, os.path.join(C.HERE, "train.py"),
               "--fold", str(t["fold"]), "--model", t["model"],
               "--desc", t["desc"], "--seed", str(t["seed"]),
               "--epochs", str(args.epochs), "--batch", str(args.batch),
               "--accum", str(args.accum), "--max-len", str(args.max_len),
               "--term-max", str(args.term_max),
               "--lr", str(args.lr), "--boundary", str(t["boundary"]),
               "--tag", t["tag"]]
        print(f"\n[{i+1}/{len(todo)}] {t['tag']}  {time.strftime('%H:%M:%S')}", flush=True)
        r = subprocess.run(cmd, cwd=C.ROOT)
        if r.returncode != 0:
            print(f"[fail] {t['tag']} returncode={r.returncode}", flush=True)
        json.dump({"task": t, "returncode": r.returncode,
                   "time": time.strftime("%Y-%m-%d %H:%M:%S")},
                  open(os.path.join(C.RUNS, "_last.json"), "w", encoding="utf-8"))


if __name__ == "__main__":
    main()
