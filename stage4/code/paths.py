# -*- coding: utf-8 -*-
"""stage4 路径与阶段三代码复用。

设计原则：**不改阶段三任何一行代码**。train_exp4.py 只 import 阶段三的
common / dataset / model / evaluate，把「优化器」这一个变量之外的东西全部固定。
阶段三的 common 用模块级常量指向 stage3_delivery/{data,stage2,runs}，
这些目录在交付包里不存在，因此在这里运行时重定向（common 的函数是运行时读属性，
重定向对 load_train / load_subgraph / train 的路径拼接都生效）。
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                      # stage4/
PROJ = os.path.dirname(ROOT)                      # 机器学习实训/


def _stage3_code_dir() -> str:
    """阶段三代码位置：环境变量 STAGE3_CODE > 同级 stage3_delivery/code > 仓库内 stage3/code。

    交付时阶段三以独立目录 stage3_delivery/ 分发，本仓库里则位于 stage3/code，
    两种布局都直接可用，不必手工设环境变量。
    """
    env = os.environ.get("STAGE3_CODE")
    if env:
        return env
    for cand in (os.path.join(PROJ, "stage3_delivery", "code"),
                 os.path.join(PROJ, "stage3", "code")):
        if os.path.isdir(cand):
            return cand
    return os.path.join(PROJ, "stage3", "code")


STAGE3 = _stage3_code_dir()

DATA_RAW = os.path.join(ROOT, "data", "raw")
STAGE2_OUT = os.path.join(ROOT, "stage2")
WORK = os.path.join(ROOT, "data")                 # folds 缓存
RUNS = os.path.join(ROOT, "runs")
MODELS = os.path.join(ROOT, "models")
REPORT = os.path.join(ROOT, "report")
FIG = os.path.join(REPORT, "figs")
CACHE = os.path.join(ROOT, "data", "enc_cache")


def bootstrap():
    """把阶段三代码挂进 sys.path 并重定向路径，返回 common 模块。"""
    for p in (STAGE3, HERE):
        if p not in sys.path:
            sys.path.insert(0, p)
    import common as C

    C.DATA_DIR = DATA_RAW
    C.STAGE2 = STAGE2_OUT
    C.WORK = WORK
    C.RUNS = RUNS
    for d in (DATA_RAW, WORK, RUNS, MODELS, REPORT, FIG, CACHE):
        os.makedirs(d, exist_ok=True)
    return C


def model_path(key: str = "biobert") -> str:
    """优先用本地目录，避免每次联网；缺失时回退 HF 名称。"""
    local = os.path.join(MODELS, {"biobert": "biobert-v1.1", "pubmedbert": "pubmedbert"}.get(key, key))
    if os.path.isdir(local) and os.path.exists(os.path.join(local, "config.json")):
        return local
    return {"biobert": "dmis-lab/biobert-v1.1",
            "pubmedbert": "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"}.get(key, key)
