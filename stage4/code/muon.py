# -*- coding: utf-8 -*-
"""Muon 优化器（混 AdamW 混合优化）—— 实验四核心工程实现。

依据：
- Muon 原始实现（K. Jordan et al. 2024）：SGD-momentum + Newton-Schulz 正交化。
- 《Muon is Scalable for LLM Training》(Moonshot, 2025) 的两条关键修正：
    (1) 必须带 weight decay，否则长步数训练权重 RMS 发散；
    (2) 逐参数更新尺度按 0.2·sqrt(max(A,B)) 缩放，把 update RMS 对到 AdamW 的 0.2~0.4 区间，
        从而可以直接复用 AdamW 调好的 lr / wd。
  更新式：W_t = W_{t-1} - lr * ( 0.2 * O_t * sqrt(max(A,B)) + wd * W_{t-1} )
  其中 O_t = NewtonSchulz5(mu * M_t + g_t)，M_t = mu * M_{t-1} + g_t。

工程约束（教师流程 PDF 阶段四）：
- 只对 encoder 的 2D 权重矩阵用 Muon；embedding / LayerNorm / bias / 分类头 / 边界指针头仍用 AdamW。
- NS 迭代 5 步，系数 a=3.4445, b=-4.7750, c=2.0315，fp32 计算。
- 与 AMP 共存：autocast 只影响前向，参数与优化器状态始终 fp32；
  GradScaler 场景下 NS 的 Frobenius 归一化使更新方向对梯度缩放不变，但 wd 项不是，
  因此使用 fp16 时必须先 unscale 再 step（HybridOptimizer 暴露 param_groups 供 scaler 检查）。
"""
from __future__ import annotations

import math
from typing import Iterable, List, Optional, Sequence, Tuple

import torch


# --------------------------------------------------------------------------- NS
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7,
                                dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """Newton-Schulz 迭代求近似正交化因子 U V^T（G = U S V^T）。

    X_0 = G / ||G||_F
    X_k = a X_{k-1} + b (X X^T) X_{k-1} + c (X X^T)^2 X_{k-1}
    多项式 f(x)=ax+bx^3+cx^5 在 1 附近有不动点，迭代后奇异值被压到 ~1，谱变平坦。

    dtype：参考实现（Keller Jordan / Moonlight）在 bf16 下算，能吃满张量核；
    实测 8GB 笔电卡上 bf16 比 fp32 快 ~3 倍（fp32 又关了 tf32）。NS 自带 Frobenius
    归一化，低精度只影响收敛精度、不影响更新方向，因此训练默认 bf16，
    验证脚本仍用 fp32 以便精确检查谱。
    """
    if G.ndim != 2:
        raise ValueError(f"Newton-Schulz 只接受 2D 矩阵，收到 shape={tuple(G.shape)}")
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.to(dtype) if dtype is not None else G.to(torch.float32)
    transposed = False
    if X.size(0) > X.size(1):          # 让参与迭代的是较瘦的维度，省算力
        X = X.mT
        transposed = True
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X


def update_scale(shape: Sequence[int], mode: str = "rms") -> float:
    """逐参数更新尺度。

    rms  : 0.2 * sqrt(max(A,B)) —— 论文式(4)，把 update RMS 对到 AdamW 的 0.2~0.4。
           768x768 -> 5.542；3072x768 -> 11.085。
    sqrt : sqrt(max(A,B)) —— 不压到 0.2 带，供敏感性实验用。
    unit : 1.0 —— 关闭尺度对齐，用于验证「不对齐会不会发散」。

    注：规程 §5.1 第 1 步写的是 0.2·√max(A,B)·‖M‖_F（乘回动量范数），那一条不走本函数，
    在 step() 里以 scale_mode="fro" 单独实现，且只作探测档 —— 它与论文式(4) 的
    「幅度与梯度解耦」相冲突，不能当作 Muon 本身。
    """
    m = max(int(shape[0]), int(shape[1]))
    if mode == "rms":
        return 0.2 * math.sqrt(m)
    if mode == "sqrt":
        return math.sqrt(m)
    if mode == "unit":
        return 1.0
    raise ValueError(f"未知 muon_scale: {mode}")


# ----------------------------------------------------------------------- Muon
class Muon(torch.optim.Optimizer):
    """矩阵参数的 Muon 优化器。只接受 ndim==2 的参数。

    状态只有一份动量缓冲（AdamW 是 exp_avg + exp_avg_sq 两份），
    因此 84.93M 个矩阵参数可省约 0.32 GiB 显存 —— 这个差值要实测记录。
    """

    def __init__(self, params, lr: float = 2e-5, momentum: float = 0.95,
                 nesterov: bool = True, ns_steps: int = 5, weight_decay: float = 0.01,
                 scale_mode: str = "rms", ns_dtype: str = "fp32"):
        if lr < 0.0:
            raise ValueError(f"lr 必须非负，收到 {lr}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"momentum 需在 [0,1)，收到 {momentum}")
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps,
                        weight_decay=weight_decay, scale_mode=scale_mode, ns_dtype=ns_dtype)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            mu = group["momentum"]
            wd = group["weight_decay"]
            ns = int(group["ns_steps"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.ndim != 2:
                    raise ValueError(f"Muon 只处理 2D 参数，收到 {tuple(p.shape)}；请检查参数分区")
                g = p.grad
                if g.is_sparse:
                    raise RuntimeError("Muon 不支持稀疏梯度")
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                buf = state["momentum_buffer"]
                buf.mul_(mu).add_(g)                      # M_t = mu*M_{t-1} + g
                g_eff = g.add(buf, alpha=mu) if group["nesterov"] else buf
                ns_dtype = torch.bfloat16 if str(group.get("ns_dtype", "fp32")) == "bf16" else torch.float32
                O = zeropower_via_newtonschulz5(g_eff, steps=ns, dtype=ns_dtype)
                if wd != 0.0:                             # decoupled weight decay，必须加
                    p.mul_(1.0 - lr * wd)
                mode = group["scale_mode"]
                if mode == "fro":
                    # 规程 §5.1 第 1 步的**字面公式**：0.2·√max(A,B)·‖M‖_F
                    # 乘回动量范数后，更新幅度重新与梯度大小挂钩 —— 这已不是 Muon 论文
                    # 式(4) 的「幅度与梯度解耦」，因此只作探测档（fold0 单折），不进主表。
                    # 注意：sc 保持 0-dim GPU 张量，不写成 float(buf.norm())。
                    # 后者会为 72 个矩阵各触发一次 GPU→CPU 同步；单次开销很小（实测整步
                    # 差异在噪声内），但属于无谓的流水线停顿，且规模越大越吃亏。
                    sc_t = buf.norm().mul(0.2 * math.sqrt(max(p.shape)))
                    p.add_(O.to(p.dtype).mul(sc_t), alpha=-lr)
                else:
                    p.add_(O.to(p.dtype), alpha=-lr * update_scale(p.shape, mode))
        return loss


# ------------------------------------------------------------- 参数分区（关键）
# 只有这些名字前缀下的 2D weight 才交给 Muon：encoder 的 12 层 attention Q/K/V/O + FFN。
MUON_ALLOW_PREFIX = "encoder.encoder.layer."
# 明确的排除项（即使 ndim==2 也不能进 Muon）
MUON_DENY_KEYS = ("LayerNorm", "layer_norm", "embeddings", "pooler", "cls_head",
                  "start_head", "end_head", "classifier", "lm_head", "decoder")


def is_muon_eligible(name: str, p: torch.Tensor) -> bool:
    if p.ndim != 2:
        return False
    if not name.startswith(MUON_ALLOW_PREFIX):
        return False
    if any(k in name for k in MUON_DENY_KEYS):
        return False
    return name.endswith(".weight")


def split_params(model) -> Tuple[List[Tuple[str, torch.Tensor]], List[Tuple[str, torch.Tensor]],
                                 List[Tuple[str, torch.Tensor]]]:
    """返回 (muon, adamw_decay, adamw_no_decay)，三者互斥且覆盖全部 requires_grad 参数。"""
    muon, decay, no_decay = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if is_muon_eligible(n, p):
            muon.append((n, p))
        elif p.ndim <= 1 or "bias" in n or "LayerNorm" in n or "layer_norm" in n:
            no_decay.append((n, p))
        else:
            decay.append((n, p))
    return muon, decay, no_decay


# ------------------------------------------------------------ 混合优化器封装
class HybridOptimizer(torch.optim.Optimizer):
    """Muon(矩阵) + AdamW(其余) 的单一入口。

    只暴露 step / zero_grad / param_groups / state_dict，从而可以直接塞进
    GradScaler 与 LambdaLR 调度器，训练循环不需要分叉。

    继承 Optimizer 但不调 super().__init__()：torch 的 LRScheduler 会做
    `isinstance(optimizer, Optimizer)` 硬校验（不通过直接 TypeError），
    而这里的 param_groups 是两个子优化器的并集，无法用基类的内部存储，
    因此只满足接口、不使用基类状态。
    """

    def __init__(self, muon: Optional[Muon], adamw: torch.optim.Optimizer,
                 names: Optional[dict] = None):
        self.muon = muon
        self.adamw = adamw
        self.names = names or {}
        self.defaults = {}
        self.state = {}
        self._step_count = 0
        # torch 2.x 的 profile_hook_step 会读这两个字典，缺了 step() 直接 AttributeError
        from collections import OrderedDict
        self._optimizer_step_pre_hooks = OrderedDict()
        self._optimizer_step_post_hooks = OrderedDict()
        self._optimizer_state_dict_pre_hooks = OrderedDict()
        self._optimizer_state_dict_post_hooks = OrderedDict()
        self._optimizer_load_state_dict_pre_hooks = OrderedDict()
        self._optimizer_load_state_dict_post_hooks = OrderedDict()
        self._warned_capturable_if_run_uncaptured = True

    @property
    def param_groups(self):
        """返回真实 group 字典的引用（不是拷贝）——LambdaLR 要就地改 lr。"""
        groups = list(self.adamw.param_groups)
        if self.muon is not None:
            groups = groups + list(self.muon.param_groups)
        return groups

    @property
    def optimizers(self):
        return [o for o in (self.muon, self.adamw) if o is not None]

    def step(self, closure=None):
        loss = None
        if closure is not None:
            loss = closure()
        if self.muon is not None:
            self.muon.step()
        self.adamw.step()
        self._step_count += 1
        return loss
    def zero_grad(self, set_to_none: bool = True):
        if self.muon is not None:
            self.muon.zero_grad(set_to_none=set_to_none)
        self.adamw.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return {"muon": self.muon.state_dict() if self.muon is not None else None,
                "adamw": self.adamw.state_dict(), "step": self._step_count}

    def load_state_dict(self, sd):
        if self.muon is not None and sd.get("muon") is not None:
            self.muon.load_state_dict(sd["muon"])
        self.adamw.load_state_dict(sd["adamw"])
        self._step_count = int(sd.get("step", 0))

    # 观测用：Muon 组与 AdamW 组的更新 RMS（教师要求记录）
    @torch.no_grad()
    def update_rms(self) -> dict:
        def _rms(opt):
            if opt is None:
                return 0.0
            tot, n = 0.0, 0
            for g in opt.param_groups:
                for p in g["params"]:
                    if p in opt.state:
                        st = opt.state[p]
                        if "momentum_buffer" in st:
                            tot += float(st["momentum_buffer"].pow(2).mean()) * p.numel()
                        elif "exp_avg" in st:
                            tot += float(st["exp_avg"].pow(2).mean()) * p.numel()
                        n += p.numel()
            return math.sqrt(tot / n) if n else 0.0

        return {"muon_momentum_rms": _rms(self.muon), "adamw_momentum_rms": _rms(self.adamw)}


@torch.no_grad()
def measure_update_rms(p_before: dict, p_after: dict) -> dict:
    """直接量 ||ΔW||_rms（比动量代理更准），用于验证 update RMS 是否落在 0.2~0.4。

    注：Muon 的 ΔW 每步含 wd 项，wd 很小时可忽略。
    """
    muon_sq = muon_n = adam_sq = adam_n = 0.0
    for k, v in p_after.items():
        b = p_before[k]
        d2 = (v.float() - b.float()).pow(2)
        if k in ("muon",):
            muon_sq += float(d2.sum())
            muon_n += d2.numel()
        elif k == "adam":
            adam_sq += float(d2.sum())
            adam_n += d2.numel()
    return {"muon_update_rms": math.sqrt(muon_sq / muon_n) if muon_n else 0.0,
            "adamw_update_rms": math.sqrt(adam_sq / adam_n) if adam_n else 0.0}


def build_optimizers(model, *, opt: str, lr: float, wd: float, muon_lr_scale: float = 1.0,
                     muon_lr: Optional[float] = None, muon_momentum: float = 0.95,
                     ns_steps: int = 5, muon_scale: str = "rms", betas=(0.9, 0.999),
                     eps: float = 1e-8, ns_dtype: str = "fp32"):
    """按 --opt 构造优化器。

    opt=adamw       : 纯 AdamW（基线 A 臂，和阶段三完全一致）
    opt=muon        : encoder 2D 矩阵走 Muon，其余 AdamW（B 臂）
    opt=muon_ridge  : 同 muon，训练循环里额外加 Ridge 惩罚（C 臂，在 train_exp4 里加）
    """
    muon_params, decay, no_decay = split_params(model)
    info = {
        "n_muon_tensors": len(muon_params),
        "n_muon_params": int(sum(p.numel() for _, p in muon_params)),
        "n_adamw_decay_tensors": len(decay),
        "n_adamw_decay_params": int(sum(p.numel() for _, p in decay)),
        "n_adamw_nodecay_tensors": len(no_decay),
        "n_adamw_nodecay_params": int(sum(p.numel() for _, p in no_decay)),
        "muon_names_sample": [n for n, _ in muon_params[:6]],
        "muon_lr": None,
    }
    total_trainable = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

    if opt == "adamw":
        # AdamW 臂必须覆盖**全部**可训参数：encoder 的 72 个矩阵也要并进 decay 组。
        # 曾经漏掉这一步（只把 decay+no_decay 交给 AdamW），结果 encoder 全程冻结在
        # 随机初始化上，fold0 test F1 只有 0.3825（正常 0.699）。下面的覆盖断言就是为了
        # 让这种错误在开跑 5 秒内直接崩掉，而不是跑完 5 分钟才发现。
        all_decay = [p for _, p in decay] + [p for _, p in muon_params]
        adamw = torch.optim.AdamW(
            [{"params": all_decay, "weight_decay": wd},
             {"params": [p for _, p in no_decay], "weight_decay": 0.0}],
            lr=lr, betas=betas, eps=eps)
        info["muon_params_in_optimizer"] = 0
        info["optimizer_covers_all"] = _assert_cover(adamw, total_trainable)
        return HybridOptimizer(None, adamw, names={"adamw": "all"}), info

    adamw_groups = [
        {"params": [p for _, p in decay], "weight_decay": wd, "name": "adamw_decay"},
        {"params": [p for _, p in no_decay], "weight_decay": 0.0, "name": "adamw_no_decay"},
    ]
    adamw = torch.optim.AdamW(adamw_groups, lr=lr, betas=betas, eps=eps)

    lr_muon = muon_lr if muon_lr is not None else lr * muon_lr_scale
    muon = Muon([p for _, p in muon_params], lr=lr_muon, momentum=muon_momentum,
                nesterov=True, ns_steps=ns_steps, weight_decay=wd, scale_mode=muon_scale,
                ns_dtype=ns_dtype)
    info["muon_lr"] = lr_muon
    info["ns_dtype"] = ns_dtype
    opt = HybridOptimizer(muon, adamw)
    info["optimizer_covers_all"] = _assert_cover(opt, total_trainable)
    return opt, info


def _assert_cover(opt, total_trainable: int) -> bool:
    """校验优化器覆盖全部可训参数、且没有参数被放进两个组（会更新两次）。"""
    ids = []
    for g in opt.param_groups:
        ids.extend(id(p) for p in g["params"])
    if len(ids) != len(set(ids)):
        raise RuntimeError("参数被重复放入多个 param_group（会被更新两次），检查分区逻辑")
    covered = sum(p.numel() for g in opt.param_groups for p in g["params"])
    if covered != total_trainable:
        raise RuntimeError(
            f"优化器只覆盖 {covered} / {total_trainable} 个可训参数"
            f"（差 {total_trainable - covered}），有参数永远不会被更新")
    return True
