# -*- coding: utf-8 -*-
"""阶段六批量推理：A 榜 20 篇 + B 榜 100 篇，共 120 篇无标注全文。"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paths as P  # noqa: E402
from infer_single import infer_docs, load_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-tag", default="f0_biobert_D2_s13_s5_adamw")
    ap.add_argument("--threshold", type=float, default=None)
    args = ap.parse_args()

    docs = []
    for name in ("PatientPheX-A.jsonl", "PatientPheX-V1-B.jsonl"):
        docs.extend(load_jsonl(os.path.join(P.DATA_RAW, name)))
    results = infer_docs(docs, args.model_tag, args.threshold)

    os.makedirs(P.OUTPUT, exist_ok=True)
    pred_path = os.path.join(P.OUTPUT, "predictions.jsonl")
    with open(pred_path, "w", encoding="utf-8", newline="\n") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    counts = [len(r["predictions"]) for r in results]
    stats = {
        "source": ["PatientPheX-A.jsonl (20)", "PatientPheX-V1-B.jsonl (100)"],
        "docs": len(results),
        "model_tag": args.model_tag,
        "threshold": results[0]["threshold"] if results else None,
        "predictions_total": sum(counts),
        "density_mean": statistics.mean(counts) if counts else 0,
        "density_median": statistics.median(counts) if counts else 0,
        "density_max": max(counts) if counts else 0,
        "anomaly_docs_over_80": [r["pmc_id"] for r, c in zip(results, counts) if c > 80],
    }
    with open(os.path.join(P.OUTPUT, "batch_stats.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
