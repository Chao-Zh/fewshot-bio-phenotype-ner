# -*- coding: utf-8 -*-
"""阶段五路径与阶段三、四代码复用。

所有写操作都落在 stage5/ 或 stage4/ 的忽略目录内。
原始数据只读，阶段三代码不改一行。
"""
from __future__ import annotations

import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PROJ = os.path.dirname(ROOT)
STAGE3 = os.path.join(PROJ, "stage3", "code")
STAGE4 = os.path.join(PROJ, "stage4")
STAGE2 = os.path.join(STAGE4, "stage2")
DATA_RAW = os.path.join(STAGE4, "data", "raw")
FOLDS_BASE = os.path.join(STAGE4, "data", "folds")
DATA = os.path.join(ROOT, "data")
RUNS = os.path.join(ROOT, "runs")
REPORT = os.path.join(ROOT, "report")
MODEL = os.path.join(STAGE4, "models", "biobert-v1.1")
MODEL_REL = "models/biobert-v1.1"
HPO_SUBGRAPH = os.path.join(STAGE2, "output", "hpo_subgraph.json")


def ensure():
    for d in (DATA, RUNS, REPORT):
        os.makedirs(d, exist_ok=True)


def bootstrap_common(variant="base"):
    """把阶段三 common 的路径重定向到阶段五数据，返回 common 模块。"""
    import sys
    if STAGE3 not in sys.path:
        sys.path.insert(0, STAGE3)
    import common as C
    C.STAGE2 = STAGE2
    C.DATA_DIR = DATA_RAW
    C.WORK = os.path.join(DATA, variant)
    C.RUNS = RUNS
    for d in (C.WORK, RUNS):
        os.makedirs(d, exist_ok=True)
    return C
