# -*- coding: utf-8 -*-
"""阶段三数据构建：文档级 5 折 + 每折「只用其余折金标」重建词表 → 候选 → 训练/验证/测试 pair。

为什么不用阶段二 output_lex 的现成 candidates：
  阶段二正式词表 lexicon_aug 是用全部 80 篇金标 surface 补出来的（in-sample），
  直接拿它在 train 上训练+评测，候选召回会虚高到 0.97，F1 不可信。
  这里对每一折 f：词表 = ontology + 其余 4 折金标 surface，f 折文档用该词表生成候选，
  从而 f 折上的数字是真正的外推口径（与阶段二 cv_recall 的 0.675/0.755 可比）。

每折样本划分（滚动）：
  test  = fold f          （16 篇，词表完全没见过它的金标）
  val   = fold (f+1)%5    （16 篇，用于早停/阈值）
  train = 其余 3 折        （48 篇）
词表由 test 折之外的全部文档（train+val）构建：val 只用于选阈值，不参与权重更新。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

sys.path.insert(0, os.path.join(C.STAGE2, "code"))
import hpo as hpo_mod        # noqa: E402
import matcher as matcher_mod  # noqa: E402


def build_fold_lexicon(docs, onto_surfaces):
    """ontology 词表 + 指定文档金标 surface（含变体）。返回 surface->set(ids)。"""
    entries = {k: set(v) for k, v in onto_surfaces.items()}
    for doc in docs:
        text = doc["_text"]
        for e in doc.get("entities", []):
            s = int(e["offset"])
            en = s + int(e["length"])
            surf = text[s:en].strip()
            if len(surf) < 3:
                continue
            ids, _ = C.split_ids(e.get("identifier", "-1"))
            if not ids:
                continue
            ids = set(ids)
            for v in hpo_mod.surface_variants(surf):
                key = v.lower()
                entries.setdefault(key, set())
                entries[key] |= ids
    return {k: sorted(v) for k, v in entries.items() if v}


def overlap_len(a, b):
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


WORD = re.compile(r"[A-Za-z0-9]+")


def _words(text, s, e):
    return [(m.start(), m.end()) for m in WORD.finditer(text, s, e)]


def boundary_variants(text, gs, ge, rng):
    """由金标 span 派生「近似候选」：丢首/末词、外扩左右各一词。

    训练折的词表是用本折金标补出来的（in-sample 覆盖≈0.97），模型见不到
    「候选只是金标子串」的样本；而外推时这种情况占三成（cover 0.69 vs overlap 0.95）。
    因此训练期显式合成这类扰动，专门训练边界指针头。
    """
    ws = _words(text, gs, ge)
    if len(ws) < 2:
        return []
    out = [
        (ws[1][0], ge),            # 丢首词
        (gs, ws[-2][1]),           # 丢末词
    ]
    m = list(WORD.finditer(text, max(0, gs - 15), gs))
    if m and gs - m[-1].end() <= 3:
        out.append((m[-1].start(), ge))      # 向左扩一词
    m2 = WORD.search(text, ge, min(len(text), ge + 15))
    if m2 and m2.start() - ge <= 3:
        out.append((gs, m2.end()))           # 向右扩一词
    return [p for p in out if p != (gs, ge) and p[1] > p[0]]


def label_candidates(cands, golds):
    """给候选打 (span,term) 标签。返回 [(cand, term_id, label, gold_span)]。"""
    rows = []
    for c in cands:
        cs, ce = c["start"], c["end"]
        ov = [g for g in golds if overlap_len((cs, ce), (g[0], g[1])) > 0]
        for tid in c["ids"]:
            best = None
            best_key = None
            for g in ov:
                if tid not in g[2]:
                    continue
                key = (overlap_len((cs, ce), (g[0], g[1])),
                       1 if (g[0] == cs and g[1] == ce) else 0)
                if best_key is None or key > best_key:
                    best_key = key
                    best = g
            if best is None:
                rows.append((c, tid, 0, None))
            else:
                rows.append((c, tid, 1, (best[0], best[1])))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=C.DATA_DIR)
    ap.add_argument("--stage2", default=C.STAGE2)
    ap.add_argument("--out", default=os.path.join(C.WORK, "folds"))
    ap.add_argument("--neg-per-pos", type=int, default=3)
    ap.add_argument("--sib-prob", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--sent-prev", type=int, default=1)
    ap.add_argument("--sent-next", type=int, default=1)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    train_path = os.path.join(args.data, "PatientPheX-train.jsonl")
    docs = C.load_train(train_path)

    with open(os.path.join(args.stage2, "output", "lexicon.json"), encoding="utf-8") as f:
        onto = json.load(f)["surfaces"]
    with open(os.path.join(args.stage2, "output", "hpo_subgraph.json"), encoding="utf-8") as f:
        sub = json.load(f)["terms"]
    meta = {tid: {"depth": t["depth"]} for tid, t in sub.items()}

    # 父子 / 深度索引，供 hard negative 采样
    children = {}
    for tid, t in sub.items():
        for p in t.get("parents", []):
            children.setdefault(p, []).append(tid)
    terms_by_depth = {}
    for tid, t in sub.items():
        terms_by_depth.setdefault(t["depth"], []).append(tid)
    all_terms = list(sub.keys())

    os.makedirs(args.out, exist_ok=True)
    stats = {}
    for f in range(C.NFOLD):
        fold_dir = os.path.join(args.out, f"fold{f}")
        os.makedirs(fold_dir, exist_ok=True)
        test_docs = [d for d in docs if d["_fold"] == f]
        val_docs = [d for d in docs if d["_fold"] == (f + 1) % C.NFOLD]
        train_docs = [d for d in docs if d["_fold"] not in (f, (f + 1) % C.NFOLD)]

        # 词表只用 test 折之外的文档（train+val）
        lex_docs = [d for d in docs if d["_fold"] != f]
        lexicon = build_fold_lexicon(lex_docs, onto)
        lex_path = os.path.join(fold_dir, "lexicon_fold.json")
        with open(lex_path, "w", encoding="utf-8") as fh:
            json.dump(lexicon, fh, ensure_ascii=False)
        autom = matcher_mod.build_automaton(lexicon)

        # 候选：每次只在这一折词表下生成
        cands_by_doc = {}
        for doc in docs:
            cs = matcher_mod.make_candidates(doc["_text"], autom, lexicon, meta)
            cands_by_doc[str(doc["pmc_id"])] = cs

        # 每折统计
        test_gold_n = sum(len(C.gold_entities(d)) for d in test_docs)
        cover = strict = 0
        for d in test_docs:
            golds = C.gold_entities(d)
            cs = cands_by_doc[str(d["pmc_id"])]
            for g in golds:
                if any(a <= g[0] and g[1] <= b for a, b, _ in [(c["start"], c["end"], c["ids"]) for c in cs]):
                    cover += 1
                if any(c["start"] == g[0] and c["end"] == g[1] and (set(c["ids"]) & g[2]) for c in cs):
                    strict += 1

        def make_rows(split_docs, split):
            rows = []
            for doc in split_docs:
                text = doc["_text"]
                golds = C.gold_entities(doc)
                cands = cands_by_doc[str(doc["pmc_id"])]
                labeled = label_candidates(cands, golds)
                for c, tid, lab, gspan in labeled:
                    ctx_s, ctx_e = C.context_span(text, c["start"], c["end"],
                                                  args.sent_prev, args.sent_next)
                    row = {
                        "pmc_id": str(doc["pmc_id"]), "fold": f, "split": split,
                        "s": c["start"], "e": c["end"],
                        "surface": text[c["start"]:c["end"]],
                        "term": tid, "label": lab,
                        "gs": gspan[0] if gspan else None, "ge": gspan[1] if gspan else None,
                        "ctx_s": ctx_s, "ctx_e": ctx_e,
                        "src": "natural",
                    }
                    rows.append(row)
                    if split == "train" and lab == 1:
                        # 边界扰动增强：候选=金标子串 / 略外扩，专门喂边界指针头
                        variants = boundary_variants(text, gspan[0], gspan[1], rng)
                        rng.shuffle(variants)
                        for (vs, ve) in variants[:2]:
                            if vs < row["ctx_s"] or ve > row["ctx_e"]:
                                continue
                            rows.append({**row, "s": vs, "e": ve,
                                         "surface": text[vs:ve], "src": "bnd_aug"})
                        # 合成负例：同父 hard negative / 词面随机干扰项
                        gold_term = tid
                        parents = sub.get(gold_term, {}).get("parents", [])
                        sibs = []
                        for p in parents:
                            sibs.extend([x for x in children.get(p, []) if x != gold_term])
                        for _ in range(args.neg_per_pos):
                            neg = None
                            if sibs and rng.random() < args.sib_prob:
                                neg = rng.choice(sibs)
                            else:
                                depth = sub.get(gold_term, {}).get("depth", 5)
                                cand_pool = terms_by_depth.get(max(0, depth + rng.choice([-1, 0, 0, 1])), [])
                                neg = rng.choice(cand_pool) if cand_pool else rng.choice(all_terms)
                            if neg == gold_term:
                                continue
                            rows.append({**row, "term": neg, "label": 0, "gs": None, "ge": None,
                                         "src": "syn_neg"})
            return rows

        train_rows = make_rows(train_docs, "train")
        val_rows = make_rows(val_docs, "val")
        test_rows = make_rows(test_docs, "test")

        for name, rows in (("train", train_rows), ("val", val_rows), ("test", test_rows)):
            C.dump_jsonl(os.path.join(fold_dir, f"{name}.jsonl"), rows)

        # 保存候选（供 E0 基线与错误分析，保证与模型用的是同一份候选）
        C.dump_jsonl(os.path.join(fold_dir, "candidates.jsonl"), [
            {"pmc_id": str(d["pmc_id"]), "fold": f, "doc_fold": d["_fold"],
             "gold": [{"s": g[0], "e": g[1], "ids": sorted(g[2])} for g in C.gold_entities(d)],
             "candidates": [{"s": c["start"], "e": c["end"], "ids": c["ids"],
                             "primary": c["primary"], "text": d["_text"][c["start"]:c["end"]]}
                            for c in cands_by_doc[str(d["pmc_id"])]]}
            for d in docs])

        pos = sum(1 for r in train_rows if r["label"] == 1)
        stats[f"fold{f}"] = {
            "lexicon_surfaces": len(lexicon),
            "test_docs": len(test_docs), "val_docs": len(val_docs), "train_docs": len(train_docs),
            "test_gold": test_gold_n,
            "test_cover": cover / test_gold_n if test_gold_n else 0,
            "test_strict_recall": strict / test_gold_n if test_gold_n else 0,
            "candidates_test": sum(len(cands_by_doc[str(d["pmc_id"])]) for d in test_docs),
            "train_rows": len(train_rows), "train_pos": pos, "val_rows": len(val_rows),
            "test_rows": len(test_rows),
        }
        print(f"[fold{f}] test_gold={test_gold_n} cover={stats[f'fold{f}']['test_cover']:.4f} "
              f"strict_recall={stats[f'fold{f}']['test_strict_recall']:.4f} "
              f"train_rows={len(train_rows)} pos={pos} val_rows={len(val_rows)} "
              f"test_rows={len(test_rows)}", flush=True)

    with open(os.path.join(args.out, "folds_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    agg = {
        "mean_test_cover": sum(s["test_cover"] for s in stats.values()) / len(stats),
        "mean_test_strict_recall": sum(s["test_strict_recall"] for s in stats.values()) / len(stats),
        "sum_test_gold": sum(s["test_gold"] for s in stats.values()),
    }
    with open(os.path.join(args.out, "folds_summary.json"), "w", encoding="utf-8") as f:
        json.dump(agg, f, ensure_ascii=False, indent=2)
    print("[summary]", json.dumps(agg, ensure_ascii=False))


if __name__ == "__main__":
    main()
