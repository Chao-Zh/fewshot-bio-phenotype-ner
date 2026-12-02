# -*- coding: utf-8 -*-
"""阶段三主模型：编码器 + 二分类头 + 两个边界指针头。

- 二分类：该候选是否属于 HP:0000118 分支且对应给定 term。
- 边界：在上下文 token 上预测 start/end 指针，把候选边界收紧/外扩到金标粒度
  （对应说明里的「两个边界偏移回归」，用 token 指针实现，映射回字符 offset 后算 F1）。
"""
from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel


class PairScorer(nn.Module):
    def __init__(self, model_name, dropout=0.1, boundary=True, local_files_only=False):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name, local_files_only=local_files_only)
        self.encoder = AutoModel.from_pretrained(model_name, local_files_only=local_files_only)
        h = self.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.cls_head = nn.Linear(h, 2)
        self.boundary = boundary
        if boundary:
            self.start_head = nn.Linear(h, 1)
            self.end_head = nn.Linear(h, 1)
        self.hidden_size = h

    def forward(self, input_ids, attention_mask, token_type_ids, ctx_len=None,
                cstart=None, cend=None):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                           token_type_ids=token_type_ids)
        h = out.last_hidden_state
        pooled = self.dropout(h[:, 0])
        logits = self.cls_head(pooled)
        res = {"logits": logits}
        if self.boundary:
            b = self.dropout(h)
            sl = self.start_head(b).squeeze(-1)
            el = self.end_head(b).squeeze(-1)
            res["start_logits"] = sl
            res["end_logits"] = el
        return res


def boundary_mask(ctx_len, cstart, cend, width=16, L=None):
    """只允许在候选附近 [-width, +width] 个 token 内预测边界。"""
    if L is None:
        L = int(ctx_len.max())
    pos = torch.arange(L, device=ctx_len.device).unsqueeze(0)
    lo = (cstart - width).clamp(min=0).unsqueeze(1)
    hi = (cend + width).unsqueeze(1)
    m = (pos >= lo) & (pos <= hi) & (pos < ctx_len.unsqueeze(1))
    return m


def loss_fn(out, label, bstart, bend, ctx_len, cstart, cend, lam_b=0.5):
    import torch.nn.functional as F
    loss = F.cross_entropy(out["logits"], label)
    parts = {"cls": float(loss.detach())}
    if "start_logits" in out:
        mask = boundary_mask(ctx_len, cstart, cend, L=out["start_logits"].size(1))
        neg = torch.finfo(out["start_logits"].dtype).min
        sl = out["start_logits"].masked_fill(~mask, neg)
        el = out["end_logits"].masked_fill(~mask, neg)
        has = (bstart >= 0).any()
        if has:
            ls = F.cross_entropy(sl, bstart, ignore_index=-100)
            le = F.cross_entropy(el, bend, ignore_index=-100)
            loss = loss + lam_b * (ls + le) * 0.5
            parts["start"] = float(ls.detach())
            parts["end"] = float(le.detach())
    parts["total"] = float(loss.detach())
    return loss, parts
