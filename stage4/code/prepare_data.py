# -*- coding: utf-8 -*-
"""实验四数据准备：把散落在各交付包里的资源拼回 stage4 可用的布局，并重建 5 折数据。

来源 → 目标：
  PatienPheX/PatientPheX/{PatientPheX-train.jsonl, hp.obo} → stage4/data/raw/
  stage2_updated_package/output/{lexicon.json, hpo_subgraph.json} → stage4/stage2/output/
  stage2_updated_package/code/{hpo.py, matcher.py} → stage4/stage2/code/
  （build_folds 只依赖这两个 stage2 模块 + ahocorasick）

然后调用阶段三 build_folds.main()（**不改它一行代码**，只把 C.STAGE2 重定向），
生成 data/folds/fold{0-4}/{train,val,test,candidates}.jsonl。

用法：
    python code/prepare_data.py --src-root "E:/学校 文件/机器学习实训"
    python code/prepare_data.py --src-root ... --build-folds 1
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as P  # noqa: E402

C = P.bootstrap()

FILES = [
    ("PatienPheX/PatienPheX/PatientPheX-train.jsonl", "data/raw/PatientPheX-train.jsonl"),
    ("PatienPheX/PatienPheX/hp.obo", "data/raw/hp.obo"),
    ("PatienPheX/PatienPheX/PatientPheX-A.jsonl", "data/raw/PatientPheX-A.jsonl"),
    ("PatienPheX/PatienPheX/PatientPheX-V1-B.jsonl", "data/raw/PatientPheX-V1-B.jsonl"),
    ("stage2_updated_package/output/lexicon.json", "stage2/output/lexicon.json"),
    ("stage2_updated_package/output/hpo_subgraph.json", "stage2/output/hpo_subgraph.json"),
    ("stage2_updated_package/code/hpo.py", "stage2/code/hpo.py"),
    ("stage2_updated_package/code/matcher.py", "stage2/code/matcher.py"),
]


def copy_resources(src_root):
    ok, miss = [], []
    for rel, dst_rel in FILES:
        s = os.path.join(src_root, rel)
        d = os.path.join(P.ROOT, dst_rel)
        os.makedirs(os.path.dirname(d), exist_ok=True)
        if not os.path.exists(s):
            miss.append(rel)
            continue
        if os.path.exists(d) and os.path.getsize(d) == os.path.getsize(s):
            ok.append(dst_rel)
            continue
        shutil.copy2(s, d)
        ok.append(dst_rel)
    print(f"[copy] 复制 {len(ok)} 个文件" + (f"，缺失 {miss}" if miss else ""), flush=True)
    return ok, miss


def build_folds(force=False):
    folds_dir = os.path.join(P.WORK, "folds")
    stats = os.path.join(folds_dir, "folds_stats.json")
    if os.path.exists(stats) and not force:
        with open(stats, encoding="utf-8") as f:
            print("[folds] 已存在，跳过：", json.dumps(json.load(f), ensure_ascii=False)[:200])
        return
    # 重定向 stage2 路径后 import，build_folds 顶部的 sys.path.insert 会用新路径
    C.STAGE2 = P.STAGE2_OUT
    os.makedirs(os.path.join(P.STAGE2_OUT, "output"), exist_ok=True)
    sys.path.insert(0, os.path.join(P.STAGE2_OUT, "code"))
    import build_folds as BF

    argv_bak = sys.argv
    sys.argv = ["build_folds", "--data", P.DATA_RAW, "--stage2", P.STAGE2_OUT,
                "--out", folds_dir, "--neg-per-pos", "3", "--sib-prob", "0.5", "--seed", "13"]
    t0 = time.time()
    try:
        BF.main()
    finally:
        sys.argv = argv_bak
    print(f"[folds] 完成 {time.time()-t0:.1f}s -> {folds_dir}", flush=True)


def verify():
    need = [os.path.join(P.DATA_RAW, "PatientPheX-train.jsonl"),
            os.path.join(P.DATA_RAW, "hp.obo"),
            os.path.join(P.STAGE2_OUT, "output", "lexicon.json"),
            os.path.join(P.STAGE2_OUT, "output", "hpo_subgraph.json")]
    miss = [p for p in need if not os.path.exists(p)]
    for f in range(5):
        d = os.path.join(P.WORK, "folds", f"fold{f}")
        for nm in ("train.jsonl", "val.jsonl", "test.jsonl", "candidates.jsonl"):
            p = os.path.join(d, nm)
            if not os.path.exists(p):
                miss.append(p)
    if miss:
        print("[verify] 缺文件：")
        for m in miss[:12]:
            print("   -", m)
        return False
    stats = json.load(open(os.path.join(P.WORK, "folds", "folds_stats.json"), encoding="utf-8"))
    print("[verify] 5 折数据就绪")
    print(f"{'fold':<6}{'train':>8}{'pos':>8}{'val':>8}{'test':>8}{'cover':>9}{'strict':>9}")
    for k, v in stats.items():
        print(f"{k:<6}{v['train_rows']:>8}{v['train_pos']:>8}{v['val_rows']:>8}"
              f"{v['test_rows']:>8}{v['test_cover']:>9.4f}{v['test_strict_recall']:>9.4f}")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-root", default=os.path.dirname(P.PROJ.rstrip("/\\")))
    ap.add_argument("--build-folds", type=int, default=1)
    ap.add_argument("--force", type=int, default=0)
    a = ap.parse_args()
    if not os.path.isdir(a.src_root):
        raise SystemExit(f"--src-root 不存在：{a.src_root}")
    copy_resources(a.src_root)
    if a.build_folds:
        build_folds(bool(a.force))
    ok = verify()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
