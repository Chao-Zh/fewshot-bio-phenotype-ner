# -*- coding: utf-8 -*-
"""阶段六路径与复用配置。"""
from __future__ import annotations

import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PROJ = os.path.dirname(ROOT)
STAGE3 = os.path.join(PROJ, "stage3", "code")
STAGE4 = os.path.join(PROJ, "stage4")
STAGE5 = os.path.join(PROJ, "stage5")
STAGE2 = os.path.join(STAGE4, "stage2")
DATA_RAW = os.path.join(STAGE4, "data", "raw")
LEXICON = os.path.join(STAGE2, "output", "lexicon.json")
HPO_SUBGRAPH = os.path.join(STAGE2, "output", "hpo_subgraph.json")
MODEL_DIR = os.path.join(STAGE4, "models", "biobert-v1.1")
RUNS = os.path.join(STAGE5, "runs")
OUTPUT = os.path.join(ROOT, "output")


def bootstrap_common():
    import sys
    if STAGE3 not in sys.path:
        sys.path.insert(0, STAGE3)
    import common as C
    C.STAGE2 = STAGE2
    C.DATA_DIR = DATA_RAW
    return C
