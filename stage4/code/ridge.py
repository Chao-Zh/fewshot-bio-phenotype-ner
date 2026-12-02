# -*- coding: utf-8 -*-
"""Ridge 高维正则（结合基因组选择 GS 领域的 ridge 先验）。

动机（必须写进报告，否则会被问「这不就是 weight decay 吗」）：
  AdamW 的 weight decay 是 **decoupled** 的：每步 p *= (1 - lr*wd)，
  它与损失函数无关，梯度里看不到它，因此对「本 batch 没提供有效梯度的方向」也算均匀收缩。
  Muon 的更新是 **谱归一化** 的：O_t 的奇异值被压到 ~1，更新幅度 ≈ 0.2*lr*sqrt(max(A,B))，
  与当前梯度大小基本解耦 —— 这既是它抗噪的来源，也意味着它**无法自适应地缩小无用方向**。
  在 20k pair 的少样本设定下，用 **coupled L2（真正的惩罚项进 loss）** 给权重加一个朝向原点的
  分量，是对 Muon 尺度不变更新的一种补偿。这就是 GS 里 ridge 对高维 marker 效应的做法：
  不加稀疏假设，只把系数往 0 压，用偏差换方差。

为什么两种 scope 的 λ 量级差 4 个数量级（必须显式说明，否则 λ 网格会踩空）：
  penalty = λ * Σ W² ，其梯度是 2λW。若对 84.93M 个 encoder 矩阵元素求和，
  仅常数项就会把 loss 抬高几十，λ 只能取 1e-6 量级且几乎不可解释；
  改用 **mean（逐元素平均）** 后 penalty 只与 W 的典型幅度有关，λ 才有可迁移含义。
  因此：
    scope=head  -> reduce=sum  （头只有 ~2.4k 元素，sum 与 loss 同量级，λ~0.1）
    scope=all   -> reduce=mean （84.93M 元素，λ~10）
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn

HEAD_KEYS = ("cls_head", "start_head", "end_head")


class RidgePenalty(nn.Module):
    """在 loss 里加 λ·Σ‖W‖²（coupled L2），只作用于权重矩阵，不含 bias / Norm。"""

    def __init__(self, model: nn.Module, lam: float = 0.1, scope: str = "head",
                 reduce: Optional[str] = None):
        super().__init__()
        self.lam = float(lam)
        self.scope = scope
        self.reduce = reduce or ("sum" if scope == "head" else "mean")
        if self.reduce not in ("sum", "mean"):
            raise ValueError(f"reduce 只能是 sum/mean，收到 {self.reduce}")
        self.params: List[Tuple[str, torch.Tensor]] = self._select(model)
        if not self.params:
            raise ValueError(f"scope={scope} 选不到任何参数，检查 HEAD_KEYS/模型命名")

    def _select(self, model: nn.Module) -> List[Tuple[str, torch.Tensor]]:
        from muon import is_muon_eligible
        out = []
        for n, p in model.named_parameters():
            if not p.requires_grad or p.ndim != 2:
                continue
            if any(k in n for k in ("LayerNorm", "layer_norm", "embeddings")):
                continue
            if self.scope == "head" and any(k in n for k in HEAD_KEYS):
                out.append((n, p))
            elif self.scope == "muon" and is_muon_eligible(n, p):
                out.append((n, p))
            elif self.scope == "all":
                out.append((n, p))
        return out

    def describe(self) -> Dict[str, object]:
        return {"ridge_lam": self.lam, "ridge_scope": self.scope, "ridge_reduce": self.reduce,
                "ridge_tensors": len(self.params),
                "ridge_params": int(sum(p.numel() for _, p in self.params)),
                "ridge_names": [n for n, _ in self.params]}

    def forward(self) -> torch.Tensor:
        if not self.params:
            return torch.zeros((), device="cpu")
        sq = sum(p.float().pow(2).sum() for _, p in self.params)
        if self.reduce == "mean":
            sq = sq / sum(p.numel() for _, p in self.params)
        return self.lam * sq

    @torch.no_grad()
    def value(self) -> float:
        return float(self.forward().detach())
