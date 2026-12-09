# -*- coding: utf-8 -*-
"""阶段五单次训练入口。

复用 stage3/code/train.py，不改其代码。只在运行时重定向路径，
并在结果落盘后写入消融标签与相对模型路径。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paths as P  # noqa: E402

C = P.bootstrap_common("base")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--variant", default="base")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--desc", default="D2", choices=["D0", "D1", "D2"])
    ap.add_argument("--boundary", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--term-max", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--fp16", type=int, default=1)
    args = ap.parse_args()

    C.WORK = os.path.join(P.DATA, args.variant)
    C.RUNS = P.RUNS

    if args.arm == "e7_filtered":
        import evaluate as E
        flagged = set()
        cp = os.path.join(C.WORK, "folds", f"fold{args.fold}", "candidates.jsonl")
        with open(cp, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                for c in d["candidates"]:
                    if c.get("primary_reason"):
                        flagged.add((str(d["pmc_id"]), c["s"], c["e"]))
        original_decide = E.decide

        def filtered_decide(pred_rows, threshold=0.5):
            kept = [r for r in pred_rows
                    if (str(r["pmc_id"]), r["cand_s"], r["cand_e"]) not in flagged]
            return original_decide(kept, threshold)

        E.decide = filtered_decide
        print(f"[e7] filtered {len(flagged)} candidates in fold{args.fold}", flush=True)

    sys.argv = [
        "train.py",
        "--fold", str(args.fold),
        "--model", P.MODEL,
        "--desc", args.desc,
        "--seed", str(args.seed),
        "--epochs", str(args.epochs),
        "--batch", str(args.batch),
        "--accum", str(args.accum),
        "--lr", str(args.lr),
        "--wd", str(args.wd),
        "--warmup", str(args.warmup),
        "--max-len", str(args.max_len),
        "--term-max", str(args.term_max),
        "--boundary", str(args.boundary),
        "--fp16", str(args.fp16),
        "--tag", args.tag,
        "--out-root", P.RUNS,
    ]
    import torch
    import train

    _orig_set_seed = train.set_seed

    def _set_seed(s):
        _orig_set_seed(s)
        torch.backends.cudnn.enabled = False

    train.set_seed = _set_seed
    train.main()

    p = os.path.join(P.RUNS, args.tag, "metrics.json")
    with open(p, encoding="utf-8") as f:
        m = json.load(f)
    m["model"] = P.MODEL_REL
    m["variant"] = args.variant
    m["arm"] = args.arm
    m["stage"] = 5
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(m, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"[stage5] tagged {args.tag} arm={args.arm}", flush=True)


if __name__ == "__main__":
    main()
