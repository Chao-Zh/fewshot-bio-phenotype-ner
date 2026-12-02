# -*- coding: utf-8 -*-
"""训练一个 (fold, backbone, 输入档位, 种子) 组合并评测。"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import evaluate as E  # noqa: E402
from dataset import BucketSampler, EncodedDataset, collate, load_subgraph  # noqa: E402
from model import PairScorer, loss_fn  # noqa: E402


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.benchmark = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass


def param_groups(model, lr, wd):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or "LayerNorm" in n or "layer_norm" in n or "bias" in n:
            no_decay.append(p)
        else:
            decay.append(p)
    return [{"params": decay, "weight_decay": wd},
            {"params": no_decay, "weight_decay": 0.0}], lr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--model", default="dmis-lab/biobert-v1.1")
    ap.add_argument("--desc", default="D2", choices=["D0", "D1", "D2"])
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--term-max", type=int, default=96)
    ap.add_argument("--boundary", type=int, default=1)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out-root", default=C.RUNS)
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--fp16", type=int, default=1)
    ap.add_argument("--eval-only-epochs", type=int, default=0)
    ap.add_argument("--limit-eval", type=int, default=0)
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fold_dir = os.path.join(C.WORK, "folds", f"fold{args.fold}")
    tag = args.tag or f"f{args.fold}_{os.path.basename(args.model)}_{args.desc}_s{args.seed}"
    out_dir = os.path.join(args.out_root, tag)
    os.makedirs(out_dir, exist_ok=True)
    print(f"[run] tag={tag} device={device} boundary={args.boundary} lr={args.lr}", flush=True)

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

    tok = AutoTokenizer.from_pretrained(args.model)
    t0 = time.time()
    from dataset import PairEncoder
    penc = PairEncoder(tok, terms, args.desc, args.max_len, args.term_max)
    train_ds = EncodedDataset(train_rows, docs_text, penc)
    val_ds = EncodedDataset(val_rows, docs_text, penc)
    test_ds = EncodedDataset(test_rows, docs_text, penc)
    print(f"[data] train={len(train_ds)} val={len(val_ds)} test={len(test_ds)} "
          f"(encode {time.time()-t0:.1f}s)", flush=True)

    model = PairScorer(args.model, boundary=bool(args.boundary)).to(device)
    if len(tok) != model.encoder.get_input_embeddings().weight.size(0):
        model.encoder.resize_token_embeddings(len(tok))
        print(f"[model] resize embeddings -> {len(tok)}", flush=True)
    groups, _ = param_groups(model, args.lr, args.wd)
    opt = torch.optim.AdamW(groups, lr=args.lr)
    steps_per_epoch = math.ceil(len(train_ds) / (args.batch * args.accum))
    total_steps = max(1, steps_per_epoch * args.epochs)
    warm = max(1, int(total_steps * args.warmup))

    def lr_at(step):
        if step < warm:
            return step / warm
        return max(0.0, (total_steps - step) / max(1, total_steps - warm))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    scaler = torch.cuda.amp.GradScaler(enabled=bool(args.fp16) and device.type == "cuda")
    sampler = BucketSampler([int(x["input_ids"].numel()) for x in train_ds], args.batch, seed=args.seed)
    loader = DataLoader(train_ds, batch_sampler=sampler, collate_fn=collate, num_workers=0)

    def run_eval(ds, boundary):
        rows = E.predict_rows(model, ds, device, bs=64, use_boundary=boundary,
                              use_amp=bool(args.fp16))
        return rows

    history = []
    best = {"val_f1": -1.0, "epoch": -1, "state": None, "thr": 0.5}
    use_b = bool(args.boundary)
    for epoch in range(1, args.epochs + 1):
        model.train()
        t_start = time.time()
        tot = n = 0
        last = time.time()
        opt.zero_grad(set_to_none=True)
        for i, batch in enumerate(loader):
            b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.cuda.amp.autocast(enabled=bool(args.fp16) and device.type == "cuda"):
                out = model(b["input_ids"], b["attention_mask"], b["token_type_ids"],
                            b["ctx_len"], b["cstart"], b["cend"])
                loss, parts = loss_fn(out, b["label"], b["bstart"], b["bend"],
                                      b["ctx_len"], b["cstart"], b["cend"])
                loss = loss / args.accum
            scaler.scale(loss).backward()
            if (i + 1) % args.accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            tot += parts["total"] * len(b["label"])
            n += len(b["label"])
            if i % 50 == 0:
                el = time.time() - last
                last = time.time()
                print(f"  e{epoch} {i}/{len(loader)} loss={tot/max(1,n):.4f} "
                      f"lr={sched.get_last_lr()[0]:.2e} {el:.1f}s", flush=True)
        train_loss = tot / max(1, n)
        mem = torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else 0
        print(f"[epoch {epoch}] loss={train_loss:.4f} peak_mem={mem:.2f}GiB", flush=True)
        torch.cuda.empty_cache()
        # 验证（只用 val 折文档的金标）
        vrows = run_eval(val_ds, use_b)
        vpred = E.decide(vrows, 0.5)
        val_pmcs = {r["pmc_id"] for r in val_rows}
        vdocs = [d for d in cand_docs if d["pmc_id"] in val_pmcs]
        vper, _ = E.score_fold(vpred, vdocs)
        vs = E.summarize(vper)
        print(f"[epoch {epoch}] loss={train_loss:.4f} val_F1={vs['f1']:.4f} "
              f"P={vs['p']:.4f} R={vs['r']:.4f} ({time.time()-t_start:.0f}s)", flush=True)
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "val": {k: vs[k] for k in ("p", "r", "f1", "tp", "fp", "fn", "f1_ci95")}})
        if vs["f1"] > best["val_f1"]:
            best = {"val_f1": vs["f1"], "epoch": epoch,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "thr": 0.5}

    # 用最佳 epoch 收尾
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    # 阈值在 val 上扫（记录在案；同时报 0.5 的敏感性）
    vrows = run_eval(val_ds, use_b)
    best_thr, best_thr_f1 = 0.5, -1
    for thr in [round(0.05 * k, 2) for k in range(3, 19)]:
        vper, _ = E.score_fold(E.decide(vrows, thr), vdocs)
        s = E.summarize(vper)
        if s["f1"] > best_thr_f1:
            best_thr, best_thr_f1 = thr, s["f1"]

    trows = run_eval(test_ds, use_b)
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
    e0["errors"] = e0err

    metrics = {
        "tag": tag, "fold": args.fold, "model": args.model, "desc": args.desc,
        "seed": args.seed, "boundary": bool(args.boundary), "lr": args.lr,
        "epochs": args.epochs, "batch": args.batch, "max_len": args.max_len,
        "best_epoch": best["epoch"], "best_val_f1": best["val_f1"],
        "tuned_threshold": best_thr, "val_tuned_f1": best_thr_f1,
        "history": history, "test": res, "e0": e0,
        "n_train": len(train_ds), "n_val": len(val_ds), "n_test": len(test_ds),
        "params": sum(p.numel() for p in model.parameters()),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    }
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    torch.save({"state": model.state_dict(), "args": vars(args)}, os.path.join(out_dir, "best.pt"))
    tok.save_pretrained(out_dir)
    pred0 = E.decide(trows, best_thr)
    C.dump_jsonl(os.path.join(out_dir, "test_pred.jsonl"),
                 [{"pmc_id": k, "pred": [{"s": s, "e": e, "id": t, "prob": round(p, 4)}
                                         for s, e, t, p in v]}
                  for k, v in pred0.items()])
    print(f"[done] {tag} best_val_F1={best['val_f1']:.4f} "
          f"test_F1@0.5={res['thr0.5']['f1']:.4f} test_F1@tuned={res['thr_tuned']['f1']:.4f} "
          f"E0_F1={e0['f1']:.4f} thr={best_thr}", flush=True)


if __name__ == "__main__":
    main()
