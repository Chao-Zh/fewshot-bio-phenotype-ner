# -*- coding: utf-8 -*-
"""E0 基线 + 候选集诊断（不依赖 torch）。"""
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C


def main():
    root = C.WORK + os.sep + "folds"
    tot = {"tp": 0, "fp": 0, "fn": 0}
    for f in range(C.NFOLD):
        p = os.path.join(root, f"fold{f}", "candidates.jsonl")
        if not os.path.exists(p):
            continue
        docs = [d for d in C.load_jsonl(p) if d.get("doc_fold") == f]
        preds = defaultdict(list)
        for d in docs:
            for c in d["candidates"]:
                preds[d["pmc_id"]].append((c["s"], c["e"], c["primary"]))
        tp = fp = fn = 0
        ov = 0
        gold_n = 0
        for d in docs:
            golds = [(g["s"], g["e"], g["ids"]) for g in d["gold"]]
            gold_n += len(golds)
            used = [False] * len(golds)
            for ps, pe, pid in sorted(preds[d["pmc_id"]]):
                for i, (gs, ge, gids) in enumerate(golds):
                    if not used[i] and gs == ps and ge == pe and pid in gids:
                        used[i] = True
                        tp += 1
                        break
            fp += len(preds[d["pmc_id"]]) - sum(used)
            fn += len(golds) - sum(used)
            for gs, ge, gids in golds:
                if any(min(pe, ge) > max(ps, gs) for ps, pe, _ in preds[d["pmc_id"]]):
                    ov += 1
        p_ = tp / (tp + fp) if tp + fp else 0
        r_ = tp / (tp + fn) if tp + fn else 0
        f1 = 2 * p_ * r_ / (p_ + r_) if p_ + r_ else 0
        print(f"fold{f} gold={gold_n} pred={tp+fp} P={p_:.4f} R={r_:.4f} F1={f1:.4f} "
              f"overlap_recall={ov/gold_n:.4f}")
        tot["tp"] += tp
        tot["fp"] += fp
        tot["fn"] += fn
    p_ = tot["tp"] / (tot["tp"] + tot["fp"])
    r_ = tot["tp"] / (tot["tp"] + tot["fn"])
    print(f"ALL E0 P={p_:.4f} R={r_:.4f} F1={2*p_*r_/(p_+r_):.4f} "
          f"({tot['tp']}/{tot['fp']}/{tot['fn']})")


if __name__ == "__main__":
    main()
