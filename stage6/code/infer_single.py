# -*- coding: utf-8 -*-
"""阶段六单篇推理：输入 PMC 全文 JSONL，输出表型三元组及分数。

输出字段对齐流程 §7：char_start、char_end、surface、hpo_id、hpo_name、score、paragraph。
后处理包含置信阈值、否定过滤和同 span 重叠合并。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paths as P  # noqa: E402

C = P.bootstrap_common()
sys.path.insert(0, os.path.join(P.STAGE2, "code"))
sys.path.insert(0, os.path.join(P.PROJ, "stage2", "code"))
sys.path.insert(0, P.STAGE3)
import evaluate as E  # noqa: E402
import matcher as M  # noqa: E402
import rules as R  # noqa: E402
from dataset import EncodedDataset, PairEncoder  # noqa: E402
from model import PairScorer  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_resources():
    with open(P.LEXICON, encoding="utf-8") as f:
        lexicon = json.load(f)["surfaces"]
    with open(P.HPO_SUBGRAPH, encoding="utf-8") as f:
        terms = json.load(f)["terms"]
    meta = {tid: {"depth": t["depth"]} for tid, t in terms.items()}
    return lexicon, terms, meta


def paragraph_of(passages, pos):
    for i, p in enumerate(passages):
        s = int(p.get("offset", 0))
        e = s + len(str(p.get("text", "")))
        if s <= pos < e:
            return str(p.get("section_type") or p.get("type") or f"passage{i}")
    return ""


def prepare_rows(doc, lexicon, meta, autom):
    text = C.rebuild_full_text(doc.get("full_text", []))
    cands = M.make_candidates(text, autom, lexicon, meta)
    tagger = R.RuleTagger(doc.get("full_text", []))
    negated = set()
    rows = []
    for c in cands:
        proxy = dict(c, start=c["start"], end=c["end"])
        tagged = tagger.tag(text, proxy)
        if tagged.get("flags", {}).get("negation"):
            negated.add((c["start"], c["end"]))
        ctx_s, ctx_e = C.context_span(text, c["start"], c["end"])
        for tid in c["ids"]:
            rows.append({
                "pmc_id": str(doc["pmc_id"]), "s": c["start"], "e": c["end"],
                "surface": text[c["start"]:c["end"]], "term": tid, "label": 0,
                "gs": None, "ge": None, "ctx_s": ctx_s, "ctx_e": ctx_e, "src": "natural",
            })
    return text, rows, negated


def merge_overlap(preds):
    by_span = {}
    for s, e, tid, prob in preds:
        k = (s, e)
        if k not in by_span or prob > by_span[k][3]:
            by_span[k] = (s, e, tid, prob)
    out = sorted(by_span.values(), key=lambda x: (x[0], x[1]))
    kept = []
    for p in out:
        if kept and p[0] < kept[-1][1]:
            continue
        kept.append(p)
    return kept


def infer_docs(docs, model_tag, threshold=None, device=None):
    lexicon, terms, meta = load_resources()
    autom = M.build_automaton(lexicon)
    tok = AutoTokenizer.from_pretrained(P.MODEL_DIR, local_files_only=True)
    penc = PairEncoder(tok, terms, "D2", 384, 64)

    mp = os.path.join(P.RUNS, model_tag, "metrics.json")
    with open(mp, encoding="utf-8") as f:
        run = json.load(f)
    if threshold is None:
        threshold = float(run.get("tuned_threshold", 0.5))
    model = PairScorer(P.MODEL_DIR, boundary=bool(run.get("boundary", 1)))
    ckpt = torch.load(os.path.join(P.RUNS, model_tag, "best.pt"), map_location="cpu")
    if len(tok) != model.encoder.get_input_embeddings().weight.size(0):
        model.encoder.resize_token_embeddings(len(tok))
    model.load_state_dict(ckpt["state"])
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    results = []
    for doc in docs:
        pmc = str(doc["pmc_id"])
        text, rows, negated = prepare_rows(doc, lexicon, meta, autom)
        ds = EncodedDataset(rows, {pmc: text}, penc)
        pred_rows = E.predict_rows(model, ds, device, bs=64, use_boundary=True,
                                   use_amp=device.type == "cuda")
        preds = E.decide(pred_rows, threshold).get(pmc, [])
        preds = [p for p in preds if (p[0], p[1]) not in negated]
        preds = merge_overlap(preds)
        items = []
        for s, e, tid, prob in preds:
            t = terms.get(tid, {})
            items.append({
                "char_start": s, "char_end": e, "surface": text[s:e],
                "hpo_id": tid, "hpo_name": t.get("name", ""),
                "score": round(float(prob), 4),
                "paragraph": paragraph_of(doc.get("full_text", []), s),
            })
        results.append({"pmc_id": pmc, "threshold": threshold,
                        "model_tag": model_tag, "predictions": items})
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-tag", default="f0_biobert_D2_s13_s5_adamw")
    ap.add_argument("--threshold", type=float, default=None)
    args = ap.parse_args()
    docs = load_jsonl(args.input)
    results = infer_docs(docs, args.model_tag, args.threshold)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[infer] {len(docs)} docs -> {args.out}, threshold={results[0]['threshold']}")


if __name__ == "__main__":
    main()
