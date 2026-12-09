# -*- coding: utf-8 -*-
"""T7：真实 BioBERT 上的复合反传等价性（规程 §5.1 第三段）。

规程原文：
    「在 T5 或 3 层 MLP 上做的等价性检查只能证明实现正确，属于单元测试；BioBERT 上
     『打分 CE + 边界回归 + 梯度累积 + bf16 autocast』的复合反传要单独跑一遍，
     两者不能互相替代。」

本脚本只做一件事：在真实 PairScorer 上，把 accum=2 与「一次双 batch」各跑一步
（从同一初始权重出发、重建优化器以清空动量），比较 §5.1 要求的四层指标：
    梯度余弦 / 更新 O_t 余弦 / 单步增量相对误差 / loss 偏差

输入用随机 token（不读金标），因此不涉及数据保密；模型权重只读不改。

用法：
    python code/probe_compat.py                 # 默认 3 个采样矩阵、L=384、B=4
    python code/probe_compat.py --layers 0,5,11 --bs 2
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as P  # noqa: E402

C = P.bootstrap()
from model import PairScorer, loss_fn          # noqa: E402  阶段三代码，不改一行
from muon import build_optimizers, zeropower_via_newtonschulz5  # noqa: E402


def make_batch(model, bs: int, L: int, seed: int = 3):
    """合成输入：全部 label=1 且 bstart 有效。

    必须让每半都有正例 —— stage3 的 loss_fn 里 `has = (bstart >= 0).any()` 是 **batch 级**
    判断，切半后若某半全无金标，边界 loss 会整段消失，那测出来的差异就不是累积误差而是
    数据切分差异了。
    """
    vocab = int(getattr(model.config, "vocab_size", 30522))
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(1000, max(1001, vocab - 1000), (bs, L), generator=g)
    mask = torch.ones(bs, L, dtype=torch.long)
    tt = torch.zeros(bs, L, dtype=torch.long)
    ctx_len = torch.full((bs,), L, dtype=torch.long)
    cstart = torch.full((bs,), 100, dtype=torch.long)
    cend = torch.full((bs,), 118, dtype=torch.long)
    label = torch.ones(bs, dtype=torch.long)
    bstart = torch.full((bs,), 106, dtype=torch.long)
    bend = torch.full((bs,), 112, dtype=torch.long)
    dev = next(model.parameters()).device
    return {k: v.to(dev) for k, v in dict(
        input_ids=ids, attention_mask=mask, token_type_ids=tt, ctx_len=ctx_len,
        cstart=cstart, cend=cend, label=label, bstart=bstart, bend=bend).items()}


def fwd_loss(model, b, accum: int, n_parts: int, part: int, amp_dtype=None):
    """与 train_exp4.py 完全同构：autocast → loss_fn → loss/accum → backward。"""
    sl = slice(part * (b["input_ids"].size(0) // n_parts),
               (part + 1) * (b["input_ids"].size(0) // n_parts)) if n_parts > 1 else slice(None)
    with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
        out = model(b["input_ids"][sl], b["attention_mask"][sl], b["token_type_ids"][sl],
                    b["ctx_len"][sl], b["cstart"][sl], b["cend"][sl])
        loss, parts = loss_fn(out, b["label"][sl], b["bstart"][sl], b["bend"][sl],
                              b["ctx_len"][sl], b["cstart"][sl], b["cend"][sl])
        loss = loss / accum
    loss.backward()
    return float(loss) * accum


def one_step(model, init_sd, batch, sample, mode: str, train_mode: bool = False,
             amp_dtype=None):
    """跑一步，返回四个量。mode ∈ {accum, single}。

    train_mode=False（默认）时用 eval()：**必须关掉 dropout**，否则 accum 的两次前向与
    single 的一次前向会各自采样不同的 mask，测出来的差异是随机性而不是累积误差。
    dropout 的影响单列（--train-mode 1），因为那正是「真实训练路径下单步不可精确等价」的原因。
    """
    model.load_state_dict(init_sd)
    model.train(train_mode)
    for p in model.parameters():
        p.grad = None
    opt, info = build_optimizers(model, opt="muon", lr=2e-5, wd=0.01,
                                 muon_momentum=0.95, ns_steps=5, ns_dtype="fp32")
    assert info["optimizer_covers_all"]

    if mode == "accum":
        l1 = fwd_loss(model, batch, accum=2, n_parts=2, part=0, amp_dtype=amp_dtype)
        l2 = fwd_loss(model, batch, accum=2, n_parts=2, part=1, amp_dtype=amp_dtype)
        loss_val = (l1 + l2) / 2.0
    else:
        loss_val = fwd_loss(model, batch, accum=1, n_parts=1, part=0, amp_dtype=amp_dtype)

    named = dict(model.named_parameters())
    grads = {n: named[n].grad.detach().clone() for n in sample}
    before = {n: named[n].detach().clone() for n in sample}

    # 首步动量为 0：M_1 = g，g_eff = g + μ·M_1 = (1+μ)·g
    mu = 0.95
    o = {n: zeropower_via_newtonschulz5(grads[n] * (1.0 + mu), steps=5,
                                        dtype=torch.float32) for n in sample}

    opt.step()
    dw = {n: (named[n].detach() - before[n]) for n in sample}
    return dict(grads=grads, o=o, dw=dw, loss=loss_val)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--len", type=int, default=384)
    ap.add_argument("--layers", default="0,6,11")
    ap.add_argument("--train-mode", type=int, default=0,
                    help="1 = 保留 dropout（真实训练路径），此时单步不可能精确等价")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "none"],
                    help="autocast 精度；none=fp32 对照，用来闭合「放大来自 bf16」的因果链")
    ap.add_argument("--out", default=os.path.join(P.REPORT, "compat_t7.json"))
    a = ap.parse_args()

    if not torch.cuda.is_available():
        sys.exit("[err] 需要 CUDA")
    print(f"[load] {P.model_path('biobert')}")
    model = PairScorer(P.model_path("biobert"), dropout=0.1, boundary=True,
                       local_files_only=True).cuda()
    n_par = sum(p.numel() for p in model.parameters())
    print(f"[load] 参数量 {n_par/1e6:.2f}M")

    want = [f"encoder.encoder.layer.{x.strip()}.attention.self.query.weight"
            for x in a.layers.split(",")]
    have = {n for n, _ in model.named_parameters()}
    sample = [n for n in want if n in have]
    if not sample:
        sys.exit(f"[err] 采样矩阵名不匹配，现有示例：{list(have)[:5]}")

    batch = make_batch(model, a.bs, a.len)
    init_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    tm = bool(a.train_mode)
    amp = torch.bfloat16 if a.dtype == "bf16" else None
    tag = ("train" if tm else "eval") + "_" + a.dtype
    print(f"[run] accum=2 ...（dropout={'开' if tm else '关'}，amp={a.dtype}）")
    r_acc = one_step(model, init_sd, batch, sample, "accum", tm, amp)
    print("[run] single ...")
    r_sin = one_step(model, init_sd, batch, sample, "single", tm, amp)

    rows, cos_g, cos_o, rel = [], [], [], []
    for n in sample:
        cg = float(F.cosine_similarity(r_acc["grads"][n].flatten().unsqueeze(0),
                                       r_sin["grads"][n].flatten().unsqueeze(0)))
        co = float(F.cosine_similarity(r_acc["o"][n].flatten().unsqueeze(0),
                                       r_sin["o"][n].flatten().unsqueeze(0)))
        den = float(r_sin["dw"][n].norm()) + 1e-12
        rr = float((r_acc["dw"][n] - r_sin["dw"][n]).norm()) / den
        cos_g.append(cg); cos_o.append(co); rel.append(rr)
        rows.append(dict(param=n, cos_grad=cg, cos_update=co, rel_err=rr,
                         dW_norm=float(r_sin["dw"][n].norm())))

    gap = abs(r_acc["loss"] - r_sin["loss"])
    res = dict(n_params=n_par, batch=a.bs, length=a.len, sample=sample,
               train_mode=tm, amp=a.dtype, rows=rows,
               min_cos_grad=min(cos_g), min_cos_update=min(cos_o),
               max_rel_err=max(rel), loss_accum=r_acc["loss"], loss_single=r_sin["loss"],
               loss_gap=gap,
               pass_=bool(min(cos_g) > 0.999 and min(cos_o) > 0.999
                          and max(rel) < 1e-3 and gap < 1e-3))
    if a.out == os.path.join(P.REPORT, "compat_t7.json"):
        a.out = os.path.join(P.REPORT, f"compat_t7_{tag}.json")
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print("\n| 矩阵 | 梯度余弦 | O_t 余弦 | 增量相对误差 | ‖ΔW‖ |")
    print("| --- | --- | --- | --- | --- |")
    for r in rows:
        print(f"| {r['param'].replace('encoder.encoder.layer.','L').replace('.attention.self.query.weight','')} "
              f"| {r['cos_grad']:.6f} | {r['cos_update']:.6f} | {r['rel_err']:.2e} | {r['dW_norm']:.4f} |")
    print(f"\n综合：梯度余弦 min={res['min_cos_grad']:.6f}｜O_t 余弦 min={res['min_cos_update']:.6f}｜"
          f"增量相对误差 max={res['max_rel_err']:.2e}｜loss 偏差={res['loss_gap']:.2e}"
          f"（accum {res['loss_accum']:.6f} vs single {res['loss_single']:.6f}）")
    print(f"[{'PASS' if res['pass_'] else 'FAIL'}] → {a.out}")
    return 0 if res["pass_"] else 1


if __name__ == "__main__":
    sys.exit(main())
