# -*- coding: utf-8 -*-
"""实验四矩阵编排（断点续跑）。

分波执行，对应「先验证再扩量」的门控策略：
  --stage w0   仅 fold0 × 三臂（1.5h 级别，工程正确性确认）
  --stage w1   5 折 × 三臂（主表，8~10h）
  --stage w2   敏感性：lr ×0.5 / ×2 ×5 折，ns10 ×2 折（可裁剪）
  --stage all  w0+w1+w2

断点续跑：runs/<tag>/metrics.json 已存在即跳过，中断后重跑同一命令即可。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as P  # noqa: E402

ARMS = {
    # A 臂：与阶段三完全一致的 AdamW 基线（同 harness 重跑，保证只差优化器）
    "A": dict(opt="adamw"),
    # B 臂：encoder 2D 矩阵走 Muon，其余 AdamW
    # ns_dtype 显式固定为 fp32：W0 的 B/C 就是 fp32 跑的，改动会让同一臂的两批结果不可比
    "B": dict(opt="muon", ns_dtype="fp32"),
    # C 臂：B + Muon 学习率 ×2（规程 §5.5 的调参臂，不参与受控结论）
    "C": dict(opt="muon", muon_lr_scale=2.0, ns_dtype="fp32"),
    # D 臂：B + Ridge 耦合 L2（作用在 cls/start/end 头）——来自项目任务书第 3 条，非规程要求
    "D": dict(opt="muon_ridge", ridge_lam=0.1, ridge_scope="head", ns_dtype="fp32"),
    # 敏感性（B_lr2 与 C 同配置，保留旧名以兼容历史命令）
    "B_lr0.5": dict(opt="muon", muon_lr_scale=0.5, ns_dtype="fp32"),
    "B_lr2": dict(opt="muon", muon_lr_scale=2.0, ns_dtype="fp32"),
    "B_ns10": dict(opt="muon", ns_steps=10, ns_dtype="fp32"),
    # 实现变体：NS 迭代用 bf16（参考实现的做法），用来量化吞吐差
    "B_nsbf16": dict(opt="muon", ns_dtype="bf16"),
    "D_lam0.01": dict(opt="muon_ridge", ridge_lam=0.01, ridge_scope="head", ns_dtype="fp32"),
    "D_lam1": dict(opt="muon_ridge", ridge_lam=1.0, ridge_scope="head", ns_dtype="fp32"),
    # ---- 补充探测：对应规程 §5.1（‖M‖_F 复原）与 §5.4/§8（WD、warmup）----
    # Bfro：严格按规程公式 0.2·√max(A,B)·‖M‖_F 复原幅度，仅作探测档，不进主表
    "Bfro": dict(opt="muon", ns_dtype="fp32", muon_scale="fro"),
    # wd=0 对照：规程 §5.4 要求「写现象必须先补 λ=0 对照」
    "A_wd0": dict(opt="adamw", wd=0.0),
    "B_wd0": dict(opt="muon", ns_dtype="fp32", wd=0.0),
    # warmup 敏感性：规程 §8「补 lr 与 warmup 敏感性」
    "A_wu05": dict(opt="adamw", warmup=0.05),
    "B_wu05": dict(opt="muon", ns_dtype="fp32", warmup=0.05),
    "A_wu20": dict(opt="adamw", warmup=0.2),
    "B_wu20": dict(opt="muon", ns_dtype="fp32", warmup=0.2),
}

TAGS = {"A": "adamw", "B": "muon", "C": "muon_lr2", "D": "muonridge",
        "B_lr0.5": "muon_lr0.5", "B_lr2": "muon_lr2", "B_ns10": "muon_ns10",
        "B_nsbf16": "muon_nsbf16", "D_lam0.01": "muonridge_lam0.01", "D_lam1": "muonridge_lam1",
        "Bfro": "muon_fro", "A_wd0": "adamw_wd0", "B_wd0": "muon_wd0",
        "A_wu05": "adamw_wu05", "B_wu05": "muon_wu05",
        "A_wu20": "adamw_wu20", "B_wu20": "muon_wu20"}

# fold0 单种子探测档（不进主表，只用于「公式/WD/warmup 差异」的因果归因）
PROBE_ARMS = ["Bfro", "A_wd0", "B_wd0", "A_wu05", "B_wu05", "A_wu20", "B_wu20"]


def plan(stage, folds_core, folds_sens, seeds):
    if stage == "probe":
        return [(folds_core[0], arm, seed, "probe")
                for seed in seeds for arm in PROBE_ARMS]
    tasks = []
    core_arms = ["A", "B", "C", "D"]
    for seed in seeds:
        for f in folds_core:
            for arm in core_arms:
                tasks.append((f, arm, seed, "core"))
    if stage in ("w2", "all"):
        for seed in seeds:
            for f in folds_sens:
                for arm in ("B_lr0.5", "B_lr2"):
                    tasks.append((f, arm, seed, "sens_lr"))
            for f in folds_sens[:2]:
                tasks.append((f, "B_ns10", seed, "sens_ns"))
            for f in folds_sens[:2]:
                tasks.append((f, "D_lam1", seed, "sens_ridge"))
            for f in folds_sens[:2]:
                tasks.append((f, "D_lam0.01", seed, "sens_ridge"))
    if stage == "w0":
        tasks = [t for t in tasks if t[0] == folds_core[0]]
    elif stage in ("w1",):
        pass
    return tasks


def tag_of(fold, arm, seed, model_key, desc):
    return f"f{fold}_{model_key}_{desc}_s{seed}_{TAGS[arm]}"


def est_time(tasks_done):
    """用已完成 run 的 sec_per_step 外推（缺省 0.28 s/step、1250 step/epoch、2 epoch）。"""
    import glob
    secs = []
    for p in glob.glob(os.path.join(P.RUNS, "*", "metrics.json")):
        try:
            m = json.load(open(p, encoding="utf-8"))
            if m.get("train_sec"):
                secs.append(m["train_sec"])
        except Exception:
            pass
    per = sum(secs) / len(secs) if secs else 0.28 * 1250 * 2
    return per, per * tasks_done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="w0",
                    choices=["w0", "w1", "w2", "probe", "all"])
    ap.add_argument("--arms", nargs="*", default=None, help="只跑指定臂，如 A B")
    ap.add_argument("--folds", nargs="*", type=int, default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=[13])
    ap.add_argument("--model-key", default="biobert")
    ap.add_argument("--desc", default="D2")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--term-max", type=int, default=64)
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--dry-run", type=int, default=0)
    ap.add_argument("--keep-going", type=int, default=1)
    a = ap.parse_args()

    folds_core = a.folds if a.folds else list(range(5))
    folds_sens = a.folds if a.folds else list(range(5))
    tasks = plan(a.stage, folds_core, folds_sens, a.seeds)
    if a.arms:
        tasks = [t for t in tasks if t[1] in a.arms]

    todo, skipped = [], []
    for fold, arm, seed, kind in tasks:
        tag = tag_of(fold, arm, seed, a.model_key, a.desc)
        if os.path.exists(os.path.join(P.RUNS, tag, "metrics.json")):
            skipped.append(tag)
        else:
            todo.append((fold, arm, seed, kind, tag))

    per, total = est_time(len(todo))
    print(f"[plan] stage={a.stage} tasks={len(tasks)} done={len(skipped)} todo={len(todo)} "
          f"| 预估 {total/3600:.1f}h（单次 {per/60:.0f}min）", flush=True)
    for fold, arm, seed, kind, tag in todo:
        print(f"   - {tag:<48} {json.dumps(ARMS[arm], ensure_ascii=False)}", flush=True)
    if a.dry_run:
        return 0
    if not todo:
        print("[plan] 无待跑任务")
        return 0

    py = sys.executable
    failed = []
    t_all = time.time()
    for i, (fold, arm, seed, kind, tag) in enumerate(todo):
        cfg = dict(ARMS[arm])
        # 基础超参先落地，再让臂配置覆盖（探针档要能把 wd / warmup 改成别的值）
        base = dict(model_key=a.model_key, desc=a.desc, seed=seed, epochs=a.epochs,
                    batch=a.batch, accum=a.accum, lr=a.lr, wd=a.wd,
                    max_len=a.max_len, term_max=a.term_max, dtype=a.dtype,
                    opt=cfg.pop("opt"))
        base.update(cfg)
        cmd = [py, "-u", os.path.join(P.HERE, "train_exp4.py"),
               "--fold", str(fold), "--tag", tag]
        for k, v in base.items():
            cmd += ["--" + k.replace("_", "-"), str(v)]
        print(f"\n[{i+1}/{len(todo)}] {tag}  {time.strftime('%H:%M:%S')}  "
              f"已用 {(time.time()-t_all)/3600:.1f}h", flush=True)
        r = subprocess.run(cmd, cwd=P.ROOT)
        if r.returncode != 0:
            failed.append(tag)
            print(f"[fail] {tag} rc={r.returncode}", flush=True)
            if not a.keep_going:
                break
    print(f"\n[summary] 完成 {len(todo)-len(failed)}/{len(todo)}，失败 {failed}，"
          f"总耗时 {(time.time()-t_all)/3600:.2f}h", flush=True)
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
