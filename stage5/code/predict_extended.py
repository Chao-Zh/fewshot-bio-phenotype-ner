# -*- coding: utf-8 -*-
"""逐样本预测落盘，并计算 HPO 映射准确率与按 HPO 分支分组的 strict F1。

只对 fold0/seed13 的默认参照和全部阶段五消融 run 执行时成本可控。
输出目录 stage5/predictions/ 不进版本控制。
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paths as P  # noqa: E402

C = P.bootstrap_common("base")
sys.path.insert(0, P.STAGE3)
import evaluate as E  # noqa: E402
from dataset import EncodedDataset, PairEncoder, load_subgraph  # noqa: E402
from model import PairScorer  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402


def load_terms():
    with open(P.HPO_SUBGRAPH, encoding="utf-8") as f:
        return json.load(f)["terms"]


def dump_one(tag):
    base = os.path.join(P.RUNS, tag)
    mp = os.path.join(base, "metrics.json")
    if not os.path.exists(mp):
        return None
    with open(mp, encoding="utf-8") as f:
        m = json.load(f)
    variant = m.get("variant", "base")
    fold = int(m["fold"])
    C.WORK = os.path.join(P.DATA, variant)
    fold_dir = os.path.join(C.WORK, "folds", f"fold{fold}")

    docs = C.load_train()
    docs_text = {str(d["pmc_id"]): d["_text"] for d in docs}
    rows = list(C.load_jsonl(os.path.join(fold_dir, "test.jsonl")))
    cand_docs = list(C.load_jsonl(os.path.join(fold_dir, "candidates.jsonl")))
    test_pmcs = {r["pmc_id"] for r in rows}
    tdocs = [d for d in cand_docs if d["pmc_id"] in test_pmcs]

    terms = load_terms()
    tok = AutoTokenizer.from_pretrained(P.MODEL, local_files_only=True)
    penc = PairEncoder(tok, terms, m.get("desc", "D2"),
                       int(m.get("max_len", 384)), int(m.get("term_max", 64)))
    ds = EncodedDataset(rows, docs_text, penc)

    model = PairScorer(P.MODEL, boundary=bool(m.get("boundary", 1)))
    ckpt = torch.load(os.path.join(base, "best.pt"), map_location="cpu")
    if len(tok) != model.encoder.get_input_embeddings().weight.size(0):
        model.encoder.resize_token_embeddings(len(tok))
    model.load_state_dict(ckpt["state"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    pred_rows = E.predict_rows(model, ds, device, bs=64,
                               use_boundary=bool(m.get("boundary", 1)),
                               use_amp=device.type == "cuda")
    preds = E.decide(pred_rows, 0.5)

    out_dir = os.path.join(P.ROOT, "predictions")
    os.makedirs(out_dir, exist_ok=True)
    out = []
    for d in tdocs:
        pmc = d["pmc_id"]
        for s, e, tid, prob in preds.get(pmc, []):
            t = terms.get(tid, {})
            out.append(dict(pmc_id=pmc, char_start=s, char_end=e,
                            surface=docs_text.get(pmc, "")[s:e], hpo_id=tid,
                            hpo_name=t.get("name", ""), branch=t.get("branch", ""),
                            score=round(float(prob), 4)))
    with open(os.path.join(out_dir, tag + ".jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return tag, out, tdocs


def extend_metrics(dumps):
    exact = id_ok = 0
    branch = collections.defaultdict(lambda: dict(tp=0, fp=0, fn=0))
    terms = load_terms()
    for tag, preds, docs in dumps:
        by_pmc = collections.defaultdict(list)
        for p in preds:
            by_pmc[str(p["pmc_id"])].append(p)
        for d in docs:
            pmc = str(d["pmc_id"])
            golds = [(g["s"], g["e"], set(g["ids"])) for g in d["gold"]]
            ps = by_pmc.get(pmc, [])
            used = [False] * len(golds)
            local_branch = collections.defaultdict(lambda: dict(tp=0, fp=0, fn=0))
            for p in sorted(ps, key=lambda x: (x["char_start"], x["char_end"])):
                hit = None
                for i, (gs, ge, gids) in enumerate(golds):
                    if not used[i] and gs == p["char_start"] and ge == p["char_end"]:
                        hit = i
                        break
                if hit is None:
                    pb = terms.get(p["hpo_id"], {}).get("branch", "")
                    if pb:
                        local_branch[pb]["fp"] += 1
                    continue
                exact += 1
                gs, ge, gids = golds[hit]
                ok = p["hpo_id"] in gids
                id_ok += int(ok)
                used[hit] = True
                pb = terms.get(p["hpo_id"], {}).get("branch", "")
                gb = {terms.get(x, {}).get("branch", "") for x in gids}
                if ok and pb:
                    local_branch[pb]["tp"] += 1
                else:
                    for b in gb:
                        if b:
                            local_branch[b]["fp"] += 1
                    if pb and pb not in gb:
                        local_branch[pb]["fp"] += 1
            for i, (gs, ge, gids) in enumerate(golds):
                if used[i]:
                    continue
                for b in {terms.get(x, {}).get("branch", "") for x in gids}:
                    if b:
                        local_branch[b]["fn"] += 1
            for b, v in local_branch.items():
                for k in ("tp", "fp", "fn"):
                    branch[b][k] += v[k]
    out = dict(hpo_mapping_accuracy=id_ok / exact if exact else 0.0,
               exact_span_matches=exact, branch_f1={})
    for b, v in branch.items():
        p = v["tp"] / (v["tp"] + v["fp"]) if v["tp"] + v["fp"] else 0.0
        r = v["tp"] / (v["tp"] + v["fn"]) if v["tp"] + v["fn"] else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        out["branch_f1"][b] = dict(n=v["tp"] + v["fn"], f1=f, p=p, r=r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=None)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if args.tags:
        tags = args.tags
    else:
        tags = sorted(os.listdir(P.RUNS)) if os.path.isdir(P.RUNS) else []
        if args.limit:
            tags = tags[:args.limit]
    dumps = []
    for tag in tags:
        r = dump_one(tag)
        if r:
            dumps.append(r)
            print(f"[predict] {tag} {len(r[1])} predictions", flush=True)
    if not dumps:
        raise SystemExit("no runs with metrics.json")
    ext = extend_metrics(dumps)
    os.makedirs(P.REPORT, exist_ok=True)
    with open(os.path.join(P.REPORT, "extended_metrics.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(ext, f, ensure_ascii=False, indent=2)
    print(json.dumps(ext, ensure_ascii=False)[:500], flush=True)


if __name__ == "__main__":
    main()
