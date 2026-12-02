# -*- coding: utf-8 -*-
"""阶段三评测：pair 打分 → 候选决策 → 边界回写 → entity-level strict F1 / span F1 / 错误五分类。"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from dataset import collate  # noqa: E402
from model import boundary_mask  # noqa: E402


@torch.no_grad()
def predict_rows(model, dataset, device, bs=64, use_boundary=True, use_amp=True):
    """对每个 (候选, term) 样本输出 prob 与边界预测，返回逐样本列表。"""
    model.eval()
    rows = []
    loader = DataLoader(dataset, batch_size=bs, shuffle=False, collate_fn=collate,
                        num_workers=0)
    start = 0
    for batch in loader:
        b = {k: v.to(device) for k, v in batch.items()}
        with torch.cuda.amp.autocast(enabled=use_amp and device.type == "cuda"):
            out = model(b["input_ids"], b["attention_mask"], b["token_type_ids"],
                        b["ctx_len"], b["cstart"], b["cend"])
        prob = F.softmax(out["logits"].float(), dim=-1)[:, 1].cpu().tolist()
        if use_boundary and "start_logits" in out:
            mask = boundary_mask(b["ctx_len"], b["cstart"], b["cend"],
                                 L=out["start_logits"].size(1))
            neg = torch.finfo(out["start_logits"].dtype).min
            si = out["start_logits"].masked_fill(~mask, neg).argmax(-1).cpu().tolist()
            ei = out["end_logits"].masked_fill(~mask, neg).argmax(-1).cpu().tolist()
        else:
            si = ei = [None] * len(prob)
        for j, p in enumerate(prob):
            meta = dataset.meta[start + j]
            ps, pe = meta["s"], meta["e"]
            if si[j] is not None:
                posmap, offs = meta["posmap"], meta["offs"]
                a = posmap[si[j]] if si[j] < len(posmap) else -1
                bb = posmap[ei[j]] if ei[j] < len(posmap) else -1
                if a >= 0 and bb >= 0 and a < len(offs) and bb < len(offs):
                    s2, e2 = offs[a][0], offs[bb][1]
                    if 0 < e2 - s2 <= 200:
                        ps, pe = s2, e2
            rows.append({
                "pmc_id": meta["pmc_id"], "cand_s": meta["s"], "cand_e": meta["e"],
                "term": meta["term"], "prob": p, "pred_s": ps, "pred_e": pe,
                "label": meta["label"], "src": meta["src"],
            })
        start += len(prob)
    return rows


def decide(pred_rows, threshold=0.5):
    """候选级决策：同一候选取概率最高的 term，超过阈值才输出。"""
    by_cand = defaultdict(list)
    for r in pred_rows:
        by_cand[(r["pmc_id"], r["cand_s"], r["cand_e"])].append(r)
    out = defaultdict(list)   # pmc -> [(s,e,term,prob)]
    seen = {}
    for (pmc, cs, ce), rs in by_cand.items():
        r = max(rs, key=lambda x: (x["prob"], -len(x["term"])))
        if r["prob"] < threshold:
            continue
        key = (pmc, r["pred_s"], r["pred_e"], r["term"])
        if key in seen:
            continue
        seen[key] = r["prob"]
        out[pmc].append((r["pred_s"], r["pred_e"], r["term"], r["prob"]))
    return out


def score_fold(preds_by_doc, cand_docs, threshold=0.5):
    """返回逐文档 (tp, fp, fn) 与错误分类。cand_docs: 候选文件里的文档记录（含 gold）。"""
    per_doc = []
    errors = defaultdict(int)
    for d in cand_docs:
        pmc = d["pmc_id"]
        golds = [(g["s"], g["e"], g["ids"]) for g in d["gold"]]
        preds = [(s, e, t) for s, e, t, _ in preds_by_doc.get(pmc, [])]
        # strict：span + id 一对一
        gold_used = [False] * len(golds)
        hit_gold = [False] * len(golds)
        tp = 0
        for (ps, pe, pid) in sorted(preds):
            for i, (gs, ge, gids) in enumerate(golds):
                if not gold_used[i] and gs == ps and ge == pe and pid in gids:
                    gold_used[i] = True
                    hit_gold[i] = True
                    tp += 1
                    break
        fp = len(preds) - tp
        fn = len(golds) - tp
        per_doc.append({"pmc_id": pmc, "tp": tp, "fp": fp, "fn": fn,
                        "gold": len(golds), "pred": len(preds)})
        # 错误五分类（沿用定义增强论文四分法 + HPO 映射错误）
        for (ps, pe, pid) in preds:
            if any(gs == ps and ge == pe and pid in gids for gs, ge, gids in golds):
                continue
            if any(gs == ps and ge == pe and pid not in gids for gs, ge, gids in golds):
                errors["HPO映射错误"] += 1
            elif any(min(pe, ge) > max(ps, gs) for gs, ge, gids in golds):
                errors["边界错误"] += 1
            else:
                errors["多抽(FP)"] += 1
        for (gs, ge, gids) in golds:
            if any(gs == ps and ge == pe and pid in gids for ps, pe, pid in preds):
                continue
            if any(min(pe, ge) > max(ps, gs) for ps, pe, pid in preds):
                errors["漏抽(边界/ID未对上)"] += 1
            else:
                errors["漏抽(未召回)"] += 1
    return per_doc, dict(errors)


def summarize(per_doc):
    tp = sum(d["tp"] for d in per_doc)
    fp = sum(d["fp"] for d in per_doc)
    fn = sum(d["fn"] for d in per_doc)
    s = C.prf(tp, fp, fn)
    lo, hi, mean = C.bootstrap_ci([(d["tp"], d["fp"], d["fn"]) for d in per_doc])
    s.update({"f1_ci95": [lo, hi], "f1_boot_mean": mean, "docs": len(per_doc)})
    return s


def e0_baseline(cand_docs):
    """阶段二 E0：候选原样输出（primary id），不学习、不调边界。"""
    preds = defaultdict(list)
    for d in cand_docs:
        for c in d["candidates"]:
            preds[d["pmc_id"]].append((c["s"], c["e"], c["primary"], 1.0))
    return preds


def span_only(per_doc_preds, cand_docs):
    """span-only F1：只看边界不看 ID。"""
    tp = fp = fn = 0
    for d in cand_docs:
        pmc = d["pmc_id"]
        golds = [(g["s"], g["e"]) for g in d["gold"]]
        preds = [(s, e) for s, e, t, _ in per_doc_preds.get(pmc, [])]
        used = [False] * len(golds)
        loc = 0
        for ps, pe in sorted(preds):
            for i, (gs, ge) in enumerate(golds):
                if not used[i] and gs == ps and ge == pe:
                    used[i] = True
                    loc += 1
                    break
        tp += loc
        fp += len(preds) - loc
        fn += len(golds) - loc
    return C.prf(tp, fp, fn)
