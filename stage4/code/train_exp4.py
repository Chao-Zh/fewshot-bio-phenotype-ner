# -*- coding: utf-8 -*-
"""实验四统一训练器：三臂（AdamW / Muon / Muon+Ridge）共用一条训练循环。

与阶段三 train.py 的差异**只有优化器与观测项**：
- 数据：同一 fold 同一 pair 数据、同一 PairEncoder（D2）、同一 BucketSampler 与种子；
- 模型：PairScorer 原样（encoder + 二分类头 + 边界指针头），不加减任何结构；
- 损失：model.loss_fn 原样，C 臂额外加 Ridge 项；
- 评测：evaluate.py 原样（strict F1 / bootstrap / 错误五分类）；
- 调度：同一 warmup+linear decay、同一 clip 1.0、同一 batch/accum。

新增：逐 step 记录 grad_norm / update RMS（Muon 组与 AdamW 组分别记）/ 吞吐 / 峰值显存。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as P  # noqa: E402

C = P.bootstrap()
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

import evaluate as E  # noqa: E402
from dataset import BucketSampler, EncodedDataset, PairEncoder, collate, load_subgraph  # noqa: E402
from model import PairScorer, loss_fn  # noqa: E402

from muon import HybridOptimizer, build_optimizers, split_params  # noqa: E402
from ridge import RidgePenalty  # noqa: E402


def set_seed(s, deterministic=True):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    if deterministic:
        # 阶段三开了 benchmark=True（快但不可复现）；实验四要为「固定种子可复现」负责
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass
    else:
        torch.backends.cudnn.benchmark = True
    try:
        # Muon 的 NS 迭代全在 fp32，关掉 tf32 让数值更稳、也好对比
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    except Exception:
        pass


# --------------------------------------------------------------- 编码缓存
def get_datasets(fold_dir, splits, docs_text, penc, cache_key, use_cache=True):
    """pair 编码与优化器无关，缓存到磁盘可省每次 run 3~5 分钟（全矩阵能省 1.5h+）。"""
    out = {}
    for name, rows in splits.items():
        cpath = os.path.join(P.CACHE, f"{cache_key}__{name}.pt")
        if use_cache and os.path.exists(cpath):
            try:
                blob = torch.load(cpath, map_location="cpu", weights_only=False)
                if blob.get("n") == len(rows):     # 行数不符（改过 limit）就不复用
                    ds = EncodedDataset.__new__(EncodedDataset)
                    ds.items, ds.meta = blob["items"], blob["meta"]
                    out[name] = ds
                    continue
            except Exception:
                pass
        ds = EncodedDataset(rows, docs_text, penc)
        if use_cache:
            try:
                torch.save({"items": ds.items, "meta": ds.meta, "n": len(rows)}, cpath)
            except Exception:
                pass
        out[name] = ds
    return out


def watch_tensors(model):
    """挑代表性的张量做 update RMS 观测：一个 768×768 attention 矩阵 + 一个头层。"""
    muon_t, head_t = None, None
    for n, p in model.named_parameters():
        if muon_t is None and p.ndim == 2 and n.endswith("layer.0.attention.self.query.weight"):
            muon_t = (n, p)
        if head_t is None and n.endswith("cls_head.weight"):
            head_t = (n, p)
    return [x for x in (muon_t, head_t) if x]


def main():
    ap = argparse.ArgumentParser()
    # 数据/模型（与阶段三同名同义）
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--model-key", default="biobert", choices=["biobert", "pubmedbert"])
    ap.add_argument("--desc", default="D2", choices=["D0", "D1", "D2"])
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--term-max", type=int, default=64)
    ap.add_argument("--boundary", type=int, default=1)
    # 实验四新增
    ap.add_argument("--opt", default="adamw", choices=["adamw", "muon", "muon_ridge"])
    ap.add_argument("--muon-lr", type=float, default=None, help="默认 = lr * muon_lr_scale")
    ap.add_argument("--muon-lr-scale", type=float, default=1.0)
    ap.add_argument("--muon-momentum", type=float, default=0.95)
    ap.add_argument("--ns-steps", type=int, default=5)
    ap.add_argument("--muon-scale", default="rms", choices=["rms", "sqrt", "unit", "fro"])
    ap.add_argument("--ns-dtype", default="fp32", choices=["bf16", "fp32"])
    ap.add_argument("--ridge-lam", type=float, default=0.1)
    ap.add_argument("--ridge-scope", default="head", choices=["head", "muon", "all"])
    ap.add_argument("--ridge-reduce", default=None, choices=[None, "sum", "mean"])
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "none"])
    ap.add_argument("--det", type=int, default=1)
    ap.add_argument("--enc-cache", type=int, default=1)
    ap.add_argument("--log-every", type=int, default=25)
    # 运行控制
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out-root", default=P.RUNS)
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--limit-eval", type=int, default=0)
    ap.add_argument("--epochs-eval-only", type=int, default=0)
    args = ap.parse_args()

    if args.dtype == "fp16":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    set_seed(args.seed, bool(args.det))
    arg_device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(arg_device)

    model_name = args.model or P.model_path(args.model_key)
    fold_dir = os.path.join(C.WORK, "folds", f"fold{args.fold}")
    if not os.path.isdir(fold_dir):
        raise SystemExit(f"[fatal] 缺少折数据 {fold_dir}，先跑：python code/prepare_data.py --build-folds 1")

    tag = args.tag or f"f{args.fold}_{args.model_key}_{args.desc}_s{args.seed}_{args.opt}"
    out_dir = os.path.join(args.out_root, tag)
    os.makedirs(out_dir, exist_ok=True)
    print(f"[run] tag={tag} opt={args.opt} device={device} dtype={args.dtype} "
          f"lr={args.lr} wd={args.wd} det={args.det}", flush=True)

    docs = C.load_train()
    docs_text = {str(d["pmc_id"]): d["_text"] for d in docs}
    terms = load_subgraph()

    train_rows = list(C.load_jsonl(os.path.join(fold_dir, "train.jsonl")))
    val_rows = list(C.load_jsonl(os.path.join(fold_dir, "val.jsonl")))
    test_rows = list(C.load_jsonl(os.path.join(fold_dir, "test.jsonl")))
    if args.limit_train:
        train_rows = train_rows[:args.limit_train]
    if args.limit_eval:
        val_rows = val_rows[:args.limit_eval]
        test_rows = test_rows[:args.limit_eval]
    cand_docs = list(C.load_jsonl(os.path.join(fold_dir, "candidates.jsonl")))

    tok = AutoTokenizer.from_pretrained(model_name, local_files_only=os.path.isdir(model_name))
    t0 = time.time()
    penc = PairEncoder(tok, terms, args.desc, args.max_len, args.term_max)
    cache_key = f"f{args.fold}_{os.path.basename(str(model_name))}_{args.desc}_{args.max_len}_{args.term_max}"
    dss = get_datasets(fold_dir, {"train": train_rows, "val": val_rows, "test": test_rows},
                       docs_text, penc, cache_key, bool(args.enc_cache))
    train_ds, val_ds, test_ds = dss["train"], dss["val"], dss["test"]
    print(f"[data] train={len(train_ds)} val={len(val_ds)} test={len(test_ds)} "
          f"(encode {time.time()-t0:.1f}s, cache={bool(args.enc_cache)})", flush=True)

    model = PairScorer(model_name, boundary=bool(args.boundary),
                       local_files_only=os.path.isdir(model_name)).to(device)
    if len(tok) != model.encoder.get_input_embeddings().weight.size(0):
        model.encoder.resize_token_embeddings(len(tok))

    opt, opt_info = build_optimizers(
        model, opt=args.opt, lr=args.lr, wd=args.wd,
        muon_lr_scale=args.muon_lr_scale, muon_lr=args.muon_lr,
        muon_momentum=args.muon_momentum, ns_steps=args.ns_steps, muon_scale=args.muon_scale,
        ns_dtype=args.ns_dtype)
    ridge = None
    if args.opt == "muon_ridge":
        ridge = RidgePenalty(model, lam=args.ridge_lam, scope=args.ridge_scope,
                             reduce=args.ridge_reduce).to(device)
    print(f"[opt] {json.dumps({k: v for k, v in opt_info.items() if k != 'muon_names_sample'}, ensure_ascii=False)}"
          + (f"\n[ridge] {json.dumps(ridge.describe(), ensure_ascii=False)}" if ridge else ""), flush=True)

    steps_per_epoch = math.ceil(len(train_ds) / (args.batch * args.accum))
    total_steps = max(1, steps_per_epoch * args.epochs)
    warm = max(1, int(total_steps * args.warmup))

    def lr_at(step):
        if step < warm:
            return step / warm
        return max(0.0, (total_steps - step) / max(1, total_steps - warm))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    use_fp16 = args.dtype == "fp16" and device.type == "cuda"
    use_bf16 = args.dtype == "bf16" and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_fp16)
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    sampler = BucketSampler([int(x["input_ids"].numel()) for x in train_ds], args.batch, seed=args.seed)
    loader = DataLoader(train_ds, batch_sampler=sampler, collate_fn=collate, num_workers=0)

    def run_eval(ds):
        return E.predict_rows(model, ds, device, bs=64, use_boundary=bool(args.boundary),
                              use_amp=(use_fp16 or use_bf16))

    watch = watch_tensors(model)
    log_path = os.path.join(out_dir, "train_log.csv")
    logf = open(log_path, "w", newline="", encoding="utf-8")
    logw = csv.writer(logf)
    logw.writerow(["step", "epoch", "loss", "lr", "grad_norm", "ridge_val",
                   "muon_rms_over_lr", "adamw_rms_over_lr", "grad_scale", "mem_gb", "sec"])

    history, step_global = [], 0
    best = {"val_f1": -1.0, "epoch": -1, "state": None, "thr": 0.5}
    last_gn = torch.tensor(0.0)
    last_lr_muon = 0.0
    t_train0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        t_start, last = time.time(), time.time()
        tot = n = 0
        opt.zero_grad(set_to_none=True)
        for i, batch in enumerate(loader):
            b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            ctx = torch.autocast("cuda", dtype=amp_dtype, enabled=(use_fp16 or use_bf16))
            with ctx:
                out = model(b["input_ids"], b["attention_mask"], b["token_type_ids"],
                            b["ctx_len"], b["cstart"], b["cend"])
                loss, parts = loss_fn(out, b["label"], b["bstart"], b["bend"],
                                      b["ctx_len"], b["cstart"], b["cend"])
                ridge_val = 0.0
                if ridge is not None:
                    rv = ridge()
                    loss = loss + rv
                    ridge_val = float(rv.detach())
                loss = loss / args.accum
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (i + 1) % args.accum == 0:
                if scaler.is_enabled():
                    scaler.unscale_(opt)
                last_gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                snap = {nm: p.detach().clone() for nm, p in watch} if step_global % 10 == 0 else None
                if scaler.is_enabled():
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                opt.zero_grad(set_to_none=True)
                lr_now = sched.get_last_lr()[0]
                lr_muon_now = (opt.muon.param_groups[0]["lr"] if opt.muon is not None else lr_now)
                last_lr_muon = lr_muon_now
                sched.step()
                step_global += 1

                if snap is not None:
                    muon_chg = adam_chg = 0.0
                    muon_n = adam_n = 0
                    for nm, p in watch:
                        d = (p.detach().float() - snap[nm].float())
                        if "attention" in nm:
                            muon_chg += float(d.pow(2).sum())
                            muon_n += d.numel()
                        else:
                            adam_chg += float(d.pow(2).sum())
                            adam_n += d.numel()
                    mem = torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else 0.0
                    logw.writerow([step_global, epoch, f"{tot/max(1,n):.6f}", f"{lr_now:.3e}",
                                   f"{float(last_gn):.4f}", f"{ridge_val:.6e}",
                                   f"{math.sqrt(muon_chg/muon_n)/max(lr_muon_now,1e-12):.4f}" if muon_n else "nan",
                                   f"{math.sqrt(adam_chg/adam_n)/max(lr_now,1e-12):.4f}" if adam_n else "nan",
                                   f"{scaler.get_scale() if scaler.is_enabled() else 1.0:.0f}",
                                   f"{mem:.3f}", f"{time.time()-last:.3f}"])
                    last = time.time()
                    logf.flush()
            tot += parts["total"] * len(b["label"])
            n += len(b["label"])
            if i % args.log_every == 0:
                print(f"  e{epoch} {i}/{len(loader)} loss={tot/max(1,n):.4f} "
                      f"lr={sched.get_last_lr()[0]:.2e} lr_muon={last_lr_muon:.2e} "
                      f"gn={float(last_gn):.3f} {time.time()-last:.1f}s", flush=True)
        train_loss = tot / max(1, n)
        mem = torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else 0
        print(f"[epoch {epoch}] loss={train_loss:.4f} peak_mem={mem:.2f}GiB "
              f"({time.time()-t_start:.0f}s)", flush=True)
        torch.cuda.empty_cache()

        vrows = run_eval(val_ds)
        vpred = E.decide(vrows, 0.5)
        val_pmcs = {r["pmc_id"] for r in val_rows}
        vdocs = [d for d in cand_docs if d["pmc_id"] in val_pmcs]
        vper, _ = E.score_fold(vpred, vdocs)
        vs = E.summarize(vper)
        print(f"[epoch {epoch}] loss={train_loss:.4f} val_F1={vs['f1']:.4f} "
              f"P={vs['p']:.4f} R={vs['r']:.4f}", flush=True)
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "val": {k: vs[k] for k in ("p", "r", "f1", "tp", "fp", "fn", "f1_ci95")},
                        "peak_mem_gb": mem, "elapsed_s": round(time.time() - t_start, 3)})
        if vs["f1"] > best["val_f1"]:
            best = {"val_f1": vs["f1"], "epoch": epoch,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "thr": 0.5}

    train_sec = time.time() - t_train0
    logf.close()

    if best["state"] is not None:
        model.load_state_dict(best["state"])
    vrows = run_eval(val_ds)
    best_thr, best_thr_f1 = 0.5, -1
    for thr in [round(0.05 * k, 2) for k in range(3, 19)]:
        vper, _ = E.score_fold(E.decide(vrows, thr), vdocs)
        s = E.summarize(vper)
        if s["f1"] > best_thr_f1:
            best_thr, best_thr_f1 = thr, s["f1"]

    trows = run_eval(test_ds)
    test_pmcs = {r["pmc_id"] for r in test_rows}
    tdocs = [d for d in cand_docs if d["pmc_id"] in test_pmcs]
    res = {}
    for name, thr in (("thr0.5", 0.5), ("thr_tuned", best_thr)):
        tp_ = E.decide(trows, thr)
        per_doc, errs = E.score_fold(tp_, tdocs)
        s = E.summarize(per_doc)
        s["span_only"] = E.span_only(tp_, tdocs)
        s["errors"] = errs
        s["threshold"] = thr
        s["per_doc"] = per_doc
        res[name] = s
    e0p = E.e0_baseline(tdocs)
    e0per, e0err = E.score_fold(e0p, tdocs)
    e0 = E.summarize(e0per)
    e0["span_only"] = E.span_only(e0p, tdocs)

    metrics = {
        "tag": tag, "fold": args.fold, "model": str(model_name), "model_key": args.model_key,
        "desc": args.desc, "seed": args.seed, "boundary": bool(args.boundary),
        "opt": args.opt,
        "lr": args.lr, "muon_lr": opt_info.get("muon_lr"), "wd": args.wd,
        "muon_momentum": args.muon_momentum, "ns_steps": args.ns_steps,
        "muon_scale": args.muon_scale, "ns_dtype": args.ns_dtype, "ridge_lam": args.ridge_lam if ridge else None,
        "ridge_scope": args.ridge_scope if ridge else None,
        "ridge_reduce": (ridge.reduce if ridge else None),
        "dtype": args.dtype, "det": bool(args.det),
        "epochs": args.epochs, "batch": args.batch, "accum": args.accum,
        "max_len": args.max_len, "term_max": args.term_max,
        "best_epoch": best["epoch"], "best_val_f1": best["val_f1"],
        "tuned_threshold": best_thr, "val_tuned_f1": best_thr_f1,
        "history": history, "test": res, "e0": e0,
        "opt_info": opt_info,
        "n_train": len(train_ds), "n_val": len(val_ds), "n_test": len(test_ds),
        "params": sum(p.numel() for p in model.parameters()),
        "train_sec": round(train_sec, 1),
        "sec_per_step": round(train_sec / max(1, step_global), 4),
        "steps": step_global,
        "peak_mem_gb": max((h["peak_mem_gb"] for h in history), default=0.0),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "argv": sys.argv[1:],
    }
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    torch.save({"state": model.state_dict(), "args": vars(args),
                "opt": opt.state_dict()}, os.path.join(out_dir, "best.pt"))
    tok.save_pretrained(out_dir)
    pred0 = E.decide(trows, best_thr)
    C.dump_jsonl(os.path.join(out_dir, "test_pred.jsonl"),
                 [{"pmc_id": k, "pred": [{"s": s, "e": e, "id": t, "prob": round(p, 4)}
                                         for s, e, t, p in v]}
                  for k, v in pred0.items()])
    print(f"[done] {tag} best_val_F1={best['val_f1']:.4f} "
          f"test_F1@0.5={res['thr0.5']['f1']:.4f} test_F1@tuned={res['thr_tuned']['f1']:.4f} "
          f"E0_F1={e0['f1']:.4f} thr={best_thr} "
          f"steps={step_global} {metrics['sec_per_step']:.3f}s/step peak={metrics['peak_mem_gb']:.2f}GiB",
          flush=True)


if __name__ == "__main__":
    main()
