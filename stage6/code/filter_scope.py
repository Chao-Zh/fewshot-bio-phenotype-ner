# -*- coding: utf-8 -*-
"""把阶段六批量预测增量过滤到 HP:0000118 子图内，输出正式结果。

原始 predictions.jsonl 与 batch_stats.json 保持不变。
子图内 term 的 alt_id 归并回主 ID，子图外 ID 丢弃，归并后同 span 同 ID 去重。
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paths as P  # noqa: E402


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=os.path.join(P.OUTPUT, "predictions.jsonl"))
    ap.add_argument("--out", default=os.path.join(P.OUTPUT, "predictions_subgraph.jsonl"))
    ap.add_argument("--stats", default=os.path.join(P.OUTPUT, "batch_stats_subgraph.json"))
    args = ap.parse_args()

    with open(P.HPO_SUBGRAPH, encoding="utf-8") as f:
        terms = json.load(f)["terms"]
    alt_to_primary = {}
    for tid, t in terms.items():
        for alt in t.get("alt_ids", []):
            alt_to_primary.setdefault(str(alt), tid)

    raw = load_jsonl(args.input)
    raw_total = sum(len(r.get("predictions", [])) for r in raw)
    dropped = 0
    remapped = 0
    deduped = 0
    out = []
    counts = []
    for r in raw:
        kept = {}
        for p in r.get("predictions", []):
            tid = str(p["hpo_id"])
            if tid in terms:
                primary = tid
            elif tid in alt_to_primary:
                primary = alt_to_primary[tid]
                remapped += 1
            else:
                dropped += 1
                continue
            q = dict(p)
            q["hpo_id"] = primary
            q["hpo_name"] = terms[primary]["name"]
            key = (q["char_start"], q["char_end"], primary)
            if key in kept:
                deduped += 1
                if q.get("score", 0) > kept[key].get("score", 0):
                    kept[key] = q
            else:
                kept[key] = q
        preds = sorted(kept.values(), key=lambda x: (x["char_start"], x["char_end"], x["hpo_id"]))
        out.append({**{k: v for k, v in r.items() if k != "predictions"}, "predictions": preds})
        counts.append(len(preds))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {
        "scope": "HP:0000118 descendants, canonical primary IDs",
        "raw_file": os.path.basename(args.input),
        "raw_predictions_total": raw_total,
        "dropped_out_of_subgraph": dropped,
        "remapped_alt_ids": remapped,
        "deduped_after_remap": deduped,
        "docs": len(out),
        "model_tag": raw[0].get("model_tag") if raw else None,
        "threshold": raw[0].get("threshold") if raw else None,
        "predictions_total": sum(counts),
        "density_mean": statistics.mean(counts) if counts else 0,
        "density_median": statistics.median(counts) if counts else 0,
        "density_max": max(counts) if counts else 0,
        "anomaly_docs_over_80": [r["pmc_id"] for r, c in zip(out, counts) if c > 80],
    }
    with open(args.stats, "w", encoding="utf-8", newline="\n") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
