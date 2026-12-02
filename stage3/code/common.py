# -*- coding: utf-8 -*-
"""阶段三公共工具：路径、全文重建、金标解析、文档级折划分、评测指标。

口径与阶段二保持一致：
- 全文用段落 offset 拼回（段间留空格），实体 offset 直接作用其上，不做 NFKC。
- 折划分沿用阶段二 cv_recall 的 `i % 5`（i = 文件行序），保证两阶段可比。
- entity-level strict：span 起止 + HPO id 同时正确才算命中，一对一匹配。
"""
from __future__ import annotations

import json
import os
import random
import re
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                      # 代码根目录（本地为 stage3/，团队仓库为 stage3/）
PROJ = os.path.dirname(ROOT)


def _resolve_stage2():
    """阶段二模块可能与本阶段平级（团队仓库 stage2/）或嵌在本阶段内（本地 stage3/stage2/）。"""
    cands = [os.path.join(PROJ, "stage2"), os.path.join(ROOT, "stage2")]
    for c in cands:
        if os.path.isdir(os.path.join(c, "code")):
            return c
    return cands[0]


def _resolve_data():
    """原始数据目录：优先 <repo>/data/raw，其次 <stage3>/data/raw。"""
    cands = [os.path.join(PROJ, "data", "raw"), os.path.join(ROOT, "data", "raw")]
    for c in cands:
        if os.path.isdir(c):
            return c
    return cands[1]


STAGE2 = _resolve_stage2()                        # 阶段二代码/产物
DATA_DIR = _resolve_data()                        # 原始数据（hp.obo + 4 个 jsonl）
WORK = os.path.join(ROOT, "data")                 # 阶段三缓存
RUNS = os.path.join(ROOT, "runs")

NFOLD = 5


# ---------------------------------------------------------------- 文本 / 金标
def rebuild_full_text(passages):
    """按全局 offset 把段落拼回全文（段间补空格），与阶段二 rebuild_full_text 等价。"""
    if not passages:
        return ""
    max_end = max(int(p["offset"]) + len(str(p.get("text", ""))) for p in passages)
    buf = [" "] * max_end
    for p in passages:
        s = int(p["offset"])
        t = str(p.get("text", ""))
        for i, ch in enumerate(t):
            if s + i < max_end:
                buf[s + i] = ch
    return "".join(buf)


def split_ids(identifier):
    raw = [x.strip() for x in str(identifier).split(";")]
    return [x for x in raw if x and x != "-1"], ("-1" in raw)


def load_train(path=None):
    path = path or os.path.join(DATA_DIR, "PatientPheX-train.jsonl")
    docs = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            d["_idx"] = i
            d["_fold"] = i % NFOLD
            d["_text"] = rebuild_full_text(d.get("full_text", []))
            docs.append(d)
    return docs


def gold_entities(doc):
    """[(start, end, set(ids), note)]，剔除 id=-1（无映射，不参与 strict）。"""
    out = []
    for e in doc.get("entities", []):
        s = int(e["offset"])
        en = s + int(e["length"])
        ids, _ = split_ids(e.get("identifier", "-1"))
        if not ids:
            continue
        out.append((s, en, set(ids), e.get("note")))
    return out


def doc_meta():
    """pmc_id -> 标题/期刊等（用于报告，可选）。"""
    return {}


# ---------------------------------------------------------------- 分词/上下文
SENT_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")


def context_span(text, start, end, sent_prev=1, sent_next=1):
    """返回覆盖「候选所在句 ±k 句」的 (ctx_start, ctx_end)。

    句子切分用轻量正则；切不准时退化为「最近换行/段落边界」，不影响 offset 正确性。
    """
    # 向左找 N 个句界
    left = start
    for _ in range(sent_prev + 1):
        m = None
        for m in SENT_END.finditer(text, 0, left):
            pass
        if m is None:
            left = 0
            break
        left = m.start()
        if left == 0:
            break
    # 向右找 N 个句界
    right = end
    for _ in range(sent_next + 1):
        m = SENT_END.search(text, right)
        if m is None:
            right = len(text)
            break
        right = m.end()
    # 别把整篇吞进来：最多 1200 字符
    if right - left > 1200:
        left = max(0, start - 500)
        right = min(len(text), end + 500)
    return left, right


# ---------------------------------------------------------------- 指标
def strict_match(preds, golds):
    """preds/golds: [(start,end,id)]，一对一贪心（先按 start 排序），返回 tp/fp/fn。"""
    golds = sorted(golds, key=lambda x: (x[0], x[1]))
    used = [False] * len(golds)
    tp = 0
    for ps, pe, pid in sorted(preds, key=lambda x: (x[0], x[1])):
        for i, (gs, ge, gid) in enumerate(golds):
            if used[i]:
                continue
            if gs == ps and ge == pe and gid == pid:
                used[i] = True
                tp += 1
                break
    return tp, len(preds) - tp, len(golds) - tp


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "p": p, "r": r, "f1": f}


def bootstrap_ci(values, n=2000, alpha=0.05, seed=13):
    """values: 每篇一个 (tp, fp, fn)。按文档重采样，返回 F1 的 95% CI。"""
    if not values:
        return (0.0, 0.0, 0.0)
    rng = random.Random(seed)
    f1s = []
    m = len(values)
    for _ in range(n):
        tp = fp = fn = 0
        for _ in range(m):
            a, b, c = values[rng.randrange(m)]
            tp += a
            fp += b
            fn += c
        f1s.append(prf(tp, fp, fn)["f1"])
    f1s.sort()
    return (f1s[int(alpha / 2 * n)], f1s[int((1 - alpha / 2) * n)], sum(f1s) / n)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def dump_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
