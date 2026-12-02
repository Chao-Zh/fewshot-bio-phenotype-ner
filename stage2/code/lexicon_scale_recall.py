# -*- coding: utf-8 -*-
"""词表规模 — 外推召回曲线。

固定 20 篇为留出集（每 4 篇取 1 篇），从其余 60 篇里采样 k 篇用于补词表，
在留出集上测 cover/overlap/strict 召回（重复 R 次取均值）。
用来回答：**补词表能不能让未见文档（≈A/B）的召回达到 85%**，以及需要补多少。

用法：
    python stage2/lexicon_scale_recall.py --data "D:\\...\\PatienPheX" --out "D:\\...\\stage2\\output"
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hpo as hpo_mod          # noqa: E402
import matcher as matcher_mod  # noqa: E402
import np_recall as np_mod      # noqa: E402


def rebuild_full_text(passages):
    if not passages:
        return ""
    max_end = max(int(p["offset"]) + len(str(p.get("text", ""))) for p in passages)
    buf = [" "] * max_end
    for p in passages:
        s = int(p["offset"]); t = str(p.get("text", ""))
        for i, ch in enumerate(t):
            if s + i < max_end:
                buf[s + i] = ch
    return "".join(buf)


def ids_of(identifier):
    return {x.strip() for x in str(identifier).split(";")
            if x.strip() and x.strip() != "-1"}


def build_aug(ontology, docs, docs_text):
    lex = {k: set(v) for k, v in ontology.items()}
    for doc in docs:
        text = docs_text[str(doc["pmc_id"])]
        for e in doc.get("entities", []):
            s = int(e["offset"]); en = s + int(e["length"])
            ids = ids_of(e.get("identifier", "-1"))
            if not ids:
                continue
            surf = text[s:en].strip()
            for v in hpo_mod.surface_variants(surf):
                lex.setdefault(v.lower(), set()).update(ids)
    return {k: sorted(v) for k, v in lex.items() if v}


def eval_on(lex, meta, held, docs_text):
    autom = matcher_mod.build_automaton(lex)
    gold_n = cov = ov = strict = pred = 0
    for doc in held:
        text = docs_text[str(doc["pmc_id"])]
        cands = matcher_mod.make_candidates(text, autom, lex, meta)
        pred += len(cands)
        cs = [(c["start"], c["end"], set(c["ids"])) for c in cands]
        for e in doc.get("entities", []):
            s = int(e["offset"]); en = s + int(e["length"])
            gids = ids_of(e.get("identifier", "-1"))
            gold_n += 1
            if any(a <= s and en <= b for a, b, _ in cs):
                cov += 1
            if any(a < en and s < b for a, b, _ in cs):
                ov += 1
            if any(a == s and b == en and (gids & gi) for a, b, gi in cs):
                strict += 1
    n = gold_n or 1
    return {"gold": gold_n, "cover": cov / n, "overlap": ov / n,
            "strict": strict / n, "pred": pred, "cands_per_doc": pred / max(len(held), 1)}


def main():
    ap = argparse.ArgumentParser(description="词表规模-外推召回曲线")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lexicon", default=None, help="ontology-only lexicon.json")
    ap.add_argument("--subgraph", default=None)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--fold-every", type=int, default=4, help="每 N 篇取 1 篇为留出")
    ap.add_argument("--np-check", action="store_true",
                    help="额外测留出集上的名词短语粗召回 span 召回（无金标）")
    args = ap.parse_args()

    lex_path = args.lexicon or os.path.join(args.out, "lexicon.json")
    sub_path = args.subgraph or os.path.join(args.out, "hpo_subgraph.json")
    with open(lex_path, encoding="utf-8") as f:
        ontology = json.load(f)["surfaces"]
    with open(sub_path, encoding="utf-8") as f:
        sub = json.load(f)["terms"]
    meta = {tid: {"depth": t["depth"], "branch": t["branch"]} for tid, t in sub.items()}
    with open(os.path.join(args.data, "PatientPheX-train.jsonl"), encoding="utf-8") as f:
        train = [json.loads(l) for l in f if l.strip()]
    docs_text = {str(d["pmc_id"]): rebuild_full_text(d.get("full_text", [])) for d in train}

    held = [d for i, d in enumerate(train) if i % args.fold_every == 0]
    pool = [d for i, d in enumerate(train) if i % args.fold_every != 0]
    print(f"held-out docs = {len(held)}, pool docs = {len(pool)}")

    base = eval_on(ontology, meta, held, docs_text)
    rows = [{"k": 0, **{kk: round(base[kk], 4) if isinstance(base[kk], float) else base[kk]
                        for kk in ("cover", "overlap", "strict", "cands_per_doc")}}]
    print(f"[k=00 ontology] cover={base['cover']:.4f} overlap={base['overlap']:.4f} "
          f"strict={base['strict']:.4f} cand/doc={base['cands_per_doc']:.1f}")

    ks = [5, 10, 20, 40, 60]
    for k in ks:
        agg = {"cover": 0.0, "overlap": 0.0, "strict": 0.0, "cands_per_doc": 0.0}
        for r in range(args.repeats):
            rng = random.Random(1000 * k + r)
            sample = rng.sample(pool, min(k, len(pool)))
            lex = build_aug(ontology, sample, docs_text)
            m = eval_on(lex, meta, held, docs_text)
            for key in agg:
                agg[key] += m[key]
        for key in agg:
            agg[key] /= args.repeats
        rows.append({"k": k, **{key: round(agg[key], 4) for key in agg}})
        print(f"[k={k:02d}] cover={agg['cover']:.4f} overlap={agg['overlap']:.4f} "
              f"strict={agg['strict']:.4f} cand/doc={agg['cands_per_doc']:.1f}")

    res = {
        "held_out_docs": len(held), "pool_docs": len(pool),
        "repeats": args.repeats,
        "note": "固定留出集，k=用于补词表的文档数；k=0 为 ontology-only。"
                "曲线用于判断补词表能否让外推召回达到 85%。",
        "rows": rows,
    }

    if args.np_check:
        heads = np_mod.derive_head_vocab(sub, min_freq=2)
        autom = matcher_mod.build_automaton(ontology)
        gn = cov = ov = 0
        for doc in held:
            text = docs_text[str(doc["pmc_id"])]
            lex_cands = matcher_mod.make_candidates(text, autom, ontology, meta)
            chunks = np_mod.build_chunks(text, heads, max_left=5, max_right=4)
            chunks = chunks | np_mod.build_segments(text, heads, max_chars=90)
            comb = np_mod.combine(lex_cands, chunks, meta, keep_unmapped=True)
            cs = [(c["start"], c["end"]) for c in comb]
            for e in doc.get("entities", []):
                s = int(e["offset"]); en = s + int(e["length"])
                gn += 1
                if any(a <= s and en <= b for a, b in cs):
                    cov += 1
                if any(a < en and s < b for a, b in cs):
                    ov += 1
        res["np_coarse_heldout"] = {
            "gold": gn,
            "cover": round(cov / (gn or 1), 4),
            "overlap": round(ov / (gn or 1), 4),
            "note": "名词短语粗召回（无金标）在留出集上的 span 召回；含未映射 span，需链接才能供阶段三用。",
        }
        print(f"[NP coarse held-out] cover={res['np_coarse_heldout']['cover']:.4f} "
              f"overlap={res['np_coarse_heldout']['overlap']:.4f}")
    with open(os.path.join(args.out, "lexicon_scale_recall.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    lines = ["# 词表规模 — 外推召回曲线", "",
             f"留出 {len(held)} 篇，补词池 {len(pool)} 篇，重复 {args.repeats} 次取均值。", "",
             "| 补词文档数 k | cover | overlap | strict | 候选/篇 |",
             "| --- | --- | --- | --- | --- |"]
    for row in rows:
        lines.append(f"| {row['k']} | {row['cover']:.4f} | {row['overlap']:.4f} | "
                     f"{row['strict']:.4f} | {row['cands_per_doc']:.1f} |")
    lines += ["", "> 若曲线在最大 k 处仍 < 0.85，说明「仅靠补词表」难以让未见文档过 gate，"
              "需要名词短语粗召回 / 实体链接或更多数据。"]
    with open(os.path.join(args.out, "lexicon_scale_recall.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("saved: lexicon_scale_recall.json / .md")


if __name__ == "__main__":
    main()
