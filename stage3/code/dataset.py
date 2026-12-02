# -*- coding: utf-8 -*-
"""pair 样本编码：上下文 + 候选 span 标记 + term 描述（D0/D1/D2）。

输入形态（对应阶段三说明 §4.1）：
  [CLS] 候选所在句±1 ... [M0] 候选原文 [M1] ... [SEP] term 名称/同义词/定义 [SEP]
[M0]/[M1] 用 BERT 词表里现成的 [unused0]/[unused1]，不扩词表、不动 embedding 形状。
输出：input_ids / attention_mask / token_type_ids（0=上下文，1=term）/ 候选与金标 token 位置。
"""
from __future__ import annotations

import json
import os
import sys

import torch
from torch.utils.data import Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402


def load_subgraph(stage2=None):
    stage2 = stage2 or C.STAGE2
    with open(os.path.join(stage2, "output", "hpo_subgraph.json"), encoding="utf-8") as f:
        return json.load(f)["terms"]


def term_text(term, desc="D0", max_syn=6):
    """D0=名称；D1=名称+同义词；D2=名称+同义词+定义。"""
    t = term
    name = t.get("name") or ""
    if desc == "D0":
        return name
    syns = []
    for s in t.get("synonyms", []):
        txt = (s.get("text") or "").strip()
        if txt and txt.lower() != name.lower() and txt not in syns:
            syns.append(txt)
    syns = syns[:max_syn]
    out = name
    if syns:
        out += " . Synonyms: " + " ; ".join(syns)
    if desc == "D2":
        d = (t.get("definition") or "").strip()
        if d:
            out += " . Definition: " + d
    return out


class PairEncoder:
    def __init__(self, tokenizer, terms, desc="D2", max_len=512, term_max=96,
                 marker_ids=None):
        self.tok = tokenizer
        self.terms = terms
        self.desc = desc
        self.max_len = max_len
        self.term_max = term_max
        if marker_ids is None:
            v = tokenizer.get_vocab()
            if "[unused0]" in v and "[unused1]" in v:
                marker_ids = [v["[unused0]"], v["[unused1]"]]
            else:
                # BioBERT / PubMedBERT 词表无 [unused*]，动态补两个标记 token
                tokenizer.add_special_tokens(
                    {"additional_special_tokens": ["<ENT>", "</ENT>"]}, replace_additional_special_tokens=False)
                v = tokenizer.get_vocab()
                marker_ids = [v["<ENT>"], v["</ENT>"]]
        self.m0, self.m1 = marker_ids
        self._ctx_cache = {}

    def _ctx_tokens(self, text, ctx_s, ctx_e):
        key = (ctx_s, ctx_e, len(text))
        enc = self._ctx_cache.get(key)
        if enc is None:
            sub = text[ctx_s:ctx_e]
            e = self.tok(sub, add_special_tokens=False, return_offsets_mapping=True,
                         verbose=False)
            enc = (e["input_ids"],
                   [(int(a) + ctx_s, int(b) + ctx_s) for a, b in e["offset_mapping"]])
            if len(self._ctx_cache) > 20000:
                self._ctx_cache.clear()
            self._ctx_cache[key] = enc
        return enc

    def encode(self, row, text):
        toks, offs = self._ctx_tokens(text, row["ctx_s"], row["ctx_e"])
        cs, ce = row["s"], row["e"]
        n = len(toks)
        # 候选 token 区间 [ta, tb)
        ta = 0
        while ta < n and offs[ta][1] <= cs:
            ta += 1
        tb = ta
        while tb < n and offs[tb][0] < ce:
            tb += 1
        if ta >= tb:  # 退化保护
            ta, tb = 0, 0
        term_s = term_text(self.terms.get(row["term"], {}), self.desc)
        tt = self.tok(term_s, add_special_tokens=False, verbose=False)["input_ids"][:self.term_max]
        if not tt:
            tt = [self.tok.unk_token_id]
        budget = self.max_len - 5 - len(tt)   # CLS + 2 markers + 2 SEP
        budget = max(32, budget)
        left = 0
        if n > budget:
            keep = tb - ta
            left = max(0, ta - max(0, (budget - keep)) // 2)
            if left + budget > n:
                left = max(0, n - budget)
            right = min(n, left + budget)
            toks = toks[left:right]
            offs = offs[left:right]
            ta -= left
            tb -= left
            n = len(toks)
            ta = max(0, min(ta, n - 1)) if n else 0
            tb = max(ta + 1, min(tb, n)) if n else 0

        # 序列组装 + token->序列位置映射（posmap 把序列位置还原成上下文 token 下标）
        seq = [self.tok.cls_token_id]
        posmap = [-1]                      # 位置 0 = [CLS]
        seq.extend(toks[:ta])
        posmap.extend(range(0, ta))
        seq.append(self.m0)
        posmap.append(-1)                  # [M0]
        seq.extend(toks[ta:tb])
        posmap.extend(range(ta, tb))
        seq.append(self.m1)
        posmap.append(-1)                  # [M1]
        seq.extend(toks[tb:])
        posmap.extend(range(tb, n))
        seq.append(self.tok.sep_token_id)
        posmap.append(-1)                  # [SEP]
        ctx_len = len(seq)
        seq.extend(tt)
        seq.append(self.tok.sep_token_id)
        ttype = [0] * ctx_len + [1] * (len(tt) + 1)
        assert len(posmap) == ctx_len and len(seq) == ctx_len + len(tt) + 1

        # 金标 token 区间（仅正例）
        bstart = bend = -100
        if row["label"] == 1 and row.get("gs") is not None:
            ga = 0
            while ga < n and offs[ga][1] <= row["gs"]:
                ga += 1
            gb = ga
            while gb < n and offs[gb][0] < row["ge"]:
                gb += 1
            if ga < gb and gb <= n:
                bstart, bend = posmap.index(ga), posmap.index(gb - 1)

        # 候选区间（推理时用于边界约束/裁剪）
        cstart = posmap.index(ta) if ta < n else 0
        cend = posmap.index(tb - 1) if 0 < tb <= n else 0

        return {
            "input_ids": seq,
            "token_type_ids": ttype,
            "attention_mask": [1] * len(seq),
            "bstart": bstart, "bend": bend,
            "cstart": cstart, "cend": cend,
            "offs": offs, "ctx_len": ctx_len, "posmap": posmap,
        }


class EncodedDataset(Dataset):
    """预先编码成定长张量列表的简单数据集（15k 样本量级，内存开销可接受）。"""

    def __init__(self, rows, docs_text, encoder):
        self.items = []
        self.meta = []
        for r in rows:
            text = docs_text[r["pmc_id"]]
            e = encoder.encode(r, text)
            self.items.append({
                "input_ids": torch.tensor(e["input_ids"], dtype=torch.long),
                "token_type_ids": torch.tensor(e["token_type_ids"], dtype=torch.long),
                "attention_mask": torch.tensor(e["attention_mask"], dtype=torch.long),
                "bstart": e["bstart"], "bend": e["bend"],
                "cstart": e["cstart"], "cend": e["cend"],
                "ctx_len": e["ctx_len"],
                "label": int(r["label"]),
            })
            self.meta.append({**r, "offs": e["offs"], "ctx_len": e["ctx_len"],
                              "posmap": e["posmap"]})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(batch):
    ml = max(len(b["input_ids"]) for b in batch)
    def pad(key, val=0):
        out = torch.full((len(batch), ml), val, dtype=torch.long)
        for i, b in enumerate(batch):
            out[i, :len(b[key])] = b[key]
        return out
    return {
        "input_ids": pad("input_ids"),
        "token_type_ids": pad("token_type_ids"),
        "attention_mask": pad("attention_mask"),
        "bstart": torch.tensor([b["bstart"] for b in batch], dtype=torch.long),
        "bend": torch.tensor([b["bend"] for b in batch], dtype=torch.long),
        "cstart": torch.tensor([b["cstart"] for b in batch], dtype=torch.long),
        "cend": torch.tensor([b["cend"] for b in batch], dtype=torch.long),
        "ctx_len": torch.tensor([b["ctx_len"] for b in batch], dtype=torch.long),
        "label": torch.tensor([b["label"] for b in batch], dtype=torch.long),
    }


class BucketSampler:
    """按长度分桶、桶内打乱，减少 padding（训练吞吐的关键）。"""

    def __init__(self, lengths, batch_size, shuffle=True, seed=0):
        self.lengths = lengths
        self.bs = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        import random
        rng = random.Random(self.seed + self.epoch)
        order = sorted(range(len(self.lengths)), key=lambda i: self.lengths[i])
        batches = [order[i:i + self.bs] for i in range(0, len(order), self.bs)]
        if self.shuffle:
            rng.shuffle(batches)
        for b in batches:
            if self.shuffle:
                rng.shuffle(b)
            yield b
        self.epoch += 1

    def __len__(self):
        return (len(self.lengths) + self.bs - 1) // self.bs
