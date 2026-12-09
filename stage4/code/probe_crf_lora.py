# -*- coding: utf-8 -*-
"""T8 / T9：规程 §5.1 结尾点名的两个 toy 实验。

原文：
    「最省事的补法是把两个 toy 实验做掉：5 类标签的两层 BiLSTM-CRF，只对 5×5 转移矩阵用
     Muon，跑 200 步对比 loss 曲线与转移矩阵奇异值谱；Q/V 挂 r=4 的 LoRA，跑 100 步看是否
    出现抖动或 NaN。各半小时内可完成，一页结果图就能替代三段解释。」

两个实验都跑在 CPU 上（很小），不与真实训练抢卡。

结论口径：这里回答的是「该不该让 Muon 碰这两类矩阵」，不是「Muon 好不好」。因此判据是
    T8：Muon 下 5×5 转移矩阵是否被推向正交（谱被压平）+ loss 是否更差
    T9：r=4 的 LoRA A/B 在 Muon 下是否出现 NaN / 梯度爆炸 / loss 抖动

用法：
    python code/probe_crf_lora.py
    python code/probe_crf_lora.py --steps8 200 --steps9 100
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as P  # noqa: E402
from muon import Muon, update_scale  # noqa: E402


# --------------------------------------------------------------------------- T8
class BiLSTMCRF(nn.Module):
    def __init__(self, vocab=100, emb=32, hid=64, n_tags=5, layers=2):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb)
        self.lstm = nn.LSTM(emb, hid, num_layers=layers, batch_first=True,
                            bidirectional=True)
        self.emit = nn.Linear(hid * 2, n_tags)
        self.trans = nn.Parameter(torch.randn(n_tags, n_tags) * 0.1)
        self.start = nn.Parameter(torch.randn(n_tags) * 0.1)
        self.end = nn.Parameter(torch.randn(n_tags) * 0.1)


def crf_nll(emis, tags, trans, start, end):
    """标准 CRF 负对数似然（前向算法 logsumexp），无 mask（定长序列）。"""
    B, T, K = emis.shape
    a = start.view(1, K) + emis[:, 0]
    for t in range(1, T):
        a = torch.logsumexp(a.unsqueeze(2) + trans.unsqueeze(0), dim=1) + emis[:, t]
    logZ = torch.logsumexp(a + end.view(1, K), dim=1)

    ar = torch.arange(B)
    s = start[tags[:, 0]] + emis[ar, 0, tags[:, 0]]
    for t in range(1, T):
        s = s + trans[tags[:, t - 1], tags[:, t]] + emis[ar, t, tags[:, t]]
    s = s + end[tags[:, -1]]
    return (logZ - s).mean()


def t8_crf(steps: int = 200, seed: int = 5, bs: int = 32, T: int = 20, lr: float = 3e-3):
    """5 类标签、两层 BiLSTM-CRF；对比「transition 走 AdamW」与「transition 走 Muon」。"""
    K = 5
    # 有结构的真实转移：0→1 与 1→2 为主，模拟 BIO 式不允许任意跳转
    P = torch.full((K, K), 0.03)
    P[0, 0], P[0, 1] = 0.15, 0.80
    P[1, 0], P[1, 2] = 0.55, 0.40
    P[2, 2], P[2, 0] = 0.60, 0.35
    P[3, 4], P[4, 4] = 0.50, 0.45

    g = torch.Generator().manual_seed(seed)
    X = torch.randint(1, 100, (bs, T), generator=g)
    tags = torch.zeros(bs, T, dtype=torch.long)
    for i in range(bs):
        cur = 0
        for t in range(T):
            tags[i, t] = cur
            cur = int(torch.multinomial(P[cur], 1, generator=g))

    out = {}
    for arm in ("adamw", "muon"):
        torch.manual_seed(seed)
        m = BiLSTMCRF()
        rest = [p for n, p in m.named_parameters() if n != "trans"]
        if arm == "adamw":
            opt_a = torch.optim.AdamW([{"params": rest}, {"params": [m.trans]}], lr=lr)
            opt_m = None
        else:
            opt_a = torch.optim.AdamW(rest, lr=lr)
            # 只让 5×5 转移矩阵进 Muon；其余（embedding/LSTM/发射层/bias）全部 AdamW
            opt_m = Muon([m.trans], lr=lr, momentum=0.95, ns_steps=5,
                         weight_decay=0.0, scale_mode="rms", ns_dtype="fp32")
        loss_hist, sv_hist = [], []
        for i in range(steps):
            opt_a.zero_grad(set_to_none=True)
            if opt_m:
                opt_m.zero_grad(set_to_none=True)
            emis = m.emit(m.lstm(m.emb(X))[0])
            loss = crf_nll(emis, tags, m.trans, m.start, m.end)
            loss.backward()
            opt_a.step()
            if opt_m:
                opt_m.step()
            loss_hist.append(float(loss))
            if i % 50 == 0 or i == steps - 1:
                sv = torch.linalg.svdvals(m.trans.detach()).tolist()
                sv_hist.append(dict(step=i, sv=[round(float(x), 4) for x in sv],
                                    cond=round(float(max(sv) / max(min(sv), 1e-12)), 2)))
        out[arm] = dict(loss=loss_hist, sv=sv_hist, final=loss_hist[-1],
                        first=loss_hist[0], trans=m.trans.detach().tolist())
    return dict(K=K, steps=steps, P_true=P.tolist(), **out)


# --------------------------------------------------------------------------- T9
class LoRALinear(nn.Module):
    """基座冻结，只训 A(r×d_in) / B(d_out×r)：这是 LoRA 的最小形式。"""

    def __init__(self, base: nn.Linear, r: int = 4, alpha: float = 1.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.A = nn.Parameter(torch.randn(r, base.in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale


class MiniAttn(nn.Module):
    """显式 Q/K/V 的单层注意力块。

    不用 nn.TransformerEncoderLayer：torch 2.x 把 QKV 打包成 in_proj_weight，
    没有独立的 q_proj/v_proj，挂不了「Q/V 各自的 LoRA」——规程 §5.1 要求的正是 Q/V。
    """

    def __init__(self, d: int = 64, nh: int = 4):
        super().__init__()
        self.nh, self.dh = nh, d // nh
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, T, D = x.shape
        h = self.ln1(x)

        def split(t):
            return t.view(B, T, self.nh, self.dh).transpose(1, 2)

        q, k, v = split(self.q(h)), split(self.k(h)), split(self.v(h))
        a = (q @ k.transpose(-1, -2) / math.sqrt(self.dh)).softmax(-1)
        x = x + self.o((a @ v).transpose(1, 2).reshape(B, T, D))
        return x + self.ff(self.ln2(x))


def t9_lora(steps: int = 100, seed: int = 9, r: int = 4, lr: float = 1e-3):
    """Q/V 挂 r=4 LoRA，主干冻结；对比 LoRA 的 A/B 走 AdamW vs 走 Muon。"""

    def build():
        torch.manual_seed(seed)
        blocks = nn.ModuleList([MiniAttn(), MiniAttn()])
        for blk in blocks:
            blk.q = LoRALinear(blk.q, r=r)
            blk.v = LoRALinear(blk.v, r=r)
        head = nn.Linear(64, 5)
        return blocks, head

    g = torch.Generator().manual_seed(seed)
    X = torch.randn(8, 32, 64, generator=g)
    y = torch.randint(0, 5, (8,), generator=g)

    out = {}
    for arm in ("adamw", "muon"):
        blocks, head = build()
        lora = [p for n, p in blocks.named_parameters() if ".A" in n or ".B" in n]
        other = [p for n, p in blocks.named_parameters() if not (".A" in n or ".B" in n)]
        other += list(head.parameters())
        opt_a = torch.optim.AdamW([{"params": lora}, {"params": other}], lr=lr)
        opt_m = None
        if arm == "muon":
            # A(r×d) 与 B(d×r) 都是 2D → 可进 Muon；r=4 意味着谱只有 4 个方向
            opt_a = torch.optim.AdamW(other, lr=lr)
            opt_m = Muon(lora, lr=lr, momentum=0.95, ns_steps=5, weight_decay=0.0,
                         scale_mode="rms", ns_dtype="fp32")
        loss_hist, gn_hist, nan_at = [], [], None
        for i in range(steps):
            opt_a.zero_grad(set_to_none=True)
            if opt_m:
                opt_m.zero_grad(set_to_none=True)
            h = X
            for blk in blocks:
                h = blk(h)
            logits = head(h.mean(1))
            loss = F.cross_entropy(logits, y)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(
                [p for p in lora + other if p.grad is not None], 1e9))  # 只观测，不裁剪
            opt_a.step()
            if opt_m:
                opt_m.step()
            if not math.isfinite(float(loss)) or not math.isfinite(gn):
                nan_at = i
                break
            loss_hist.append(float(loss))
            gn_hist.append(gn)
        # 训练后 A/B 的谱：NS 是否把 r 个奇异值压成同值（低秩结构被抹平）
        sd = {}
        for n, p in blocks.named_parameters():
            if ".A" in n or ".B" in n:
                sv = torch.linalg.svdvals(p.detach())
                sd[n.split("blocks.")[-1]] = dict(
                    sv=[round(float(x), 5) for x in sv],
                    ratio=round(float(sv.max() / max(float(sv.min()), 1e-12)), 3))
        out[arm] = dict(loss=loss_hist, grad_norm=gn_hist, nan_at=nan_at,
                        first=loss_hist[0] if loss_hist else None,
                        final=loss_hist[-1] if loss_hist else None,
                        max_gn=max(gn_hist) if gn_hist else None,
                        sv=sd)
    return dict(steps=steps, r=r, lr=lr, **out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps8", type=int, default=200)
    ap.add_argument("--steps9", type=int, default=100)
    ap.add_argument("--out", default=os.path.join(P.REPORT, "compat_t8_t9.json"))
    a = ap.parse_args()

    print("[T8] 两层 BiLSTM-CRF，5 类标签，只对 5×5 转移矩阵用 Muon ...")
    r8 = t8_crf(steps=a.steps8)
    print(f"  AdamW : {r8['adamw']['first']:.4f} → {r8['adamw']['final']:.4f}")
    print(f"  Muon  : {r8['muon']['first']:.4f} → {r8['muon']['final']:.4f}")
    for arm in ("adamw", "muon"):
        last = r8[arm]["sv"][-1]
        print(f"  {arm:6s} 末步 trans 奇异值 {last['sv']}  cond={last['cond']}")

    print("[T9] Q/V 挂 r=4 LoRA，主干冻结，100 步 ...")
    r9 = t9_lora(steps=a.steps9)
    for arm in ("adamw", "muon"):
        d = r9[arm]
        print(f"  {arm:6s} loss {d['first']:.4f} → {d['final']:.4f}｜grad_norm max {d['max_gn']:.3e}"
              f"｜NaN at {d['nan_at']}")
        for k, v in d["sv"].items():
            print(f"         {k:24s} σ={v['sv']}  σmax/σmin={v['ratio']}")

    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(dict(t8=r8, t9=r9), f, ensure_ascii=False, indent=2)
    print(f"\n[ok] → {a.out}")


if __name__ == "__main__":
    main()
