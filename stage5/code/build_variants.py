# -*- coding: utf-8 -*-
"""构建阶段五消融所需的折数据变体。

base：复制 stage4/data/folds，供 E2/E4 使用。
e3：同父 hard negative 概率改为 0，其余与 base 完全一致。
e5_win510s128 / e5_win510s256 / e5_trunc：只替换 context_span，折归属不变。
e7：在候选上附加四类规则标签，供评测端过滤。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paths as P  # noqa: E402

C = P.bootstrap_common("base")


def copy_folds(src, dst):
    if os.path.abspath(src) == os.path.abspath(dst):
        return
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def build_e3():
    out = os.path.join(P.DATA, "e3")
    os.makedirs(out, exist_ok=True)
    sys.argv = [
        "build_folds.py",
        "--data", P.DATA_RAW,
        "--stage2", P.STAGE2,
        "--out", os.path.join(out, "folds"),
        "--neg-per-pos", "3",
        "--sib-prob", "0",
        "--seed", "13",
    ]
    import build_folds as BF
    BF.main()


def make_window_context(tokenizer, window=510, stride=128, trunc=False):
    cache = {}

    def offsets_of(text):
        key = (len(text), hash(text))
        if key not in cache:
            e = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                          verbose=False)
            cache[key] = [(int(a), int(b)) for a, b in e["offset_mapping"]]
        return cache[key]

    def ctx(text, start, end, sent_prev=1, sent_next=1):
        offs = offsets_of(text)
        if not offs:
            return 0, len(text)
        if trunc:
            return 0, min(len(text), offs[min(window, len(offs)) - 1][1])
        hits = [i for i, (a, b) in enumerate(offs) if b > start and a < end]
        if not hits:
            return 0, min(len(text), offs[min(window, len(offs)) - 1][1])
        lo_hit, hi_hit = hits[0], hits[-1]
        best = None
        pos = 0
        while pos < len(offs):
            hi = min(pos + window, len(offs))
            if hi <= lo_hit:
                pos += stride
                continue
            if pos > hi_hit:
                break
            if pos <= lo_hit and hi > hi_hit:
                left_ctx = lo_hit - pos
                right_ctx = hi - hi_hit
                key = (left_ctx + right_ctx, min(left_ctx, right_ctx))
                if best is None or key > best[0]:
                    best = (key, pos, hi)
            pos += stride
        if best is None:
            pos = max(0, lo_hit - window // 2)
            best = ((0, 0), pos, min(pos + window, len(offs)))
        _, a, b = best
        return offs[a][0], min(len(text), offs[b - 1][1])

    return ctx


def build_e5(mode):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(P.MODEL, local_files_only=True)
    if mode == "e5_win510s128":
        fn = make_window_context(tok, 510, 128)
    elif mode == "e5_win510s256":
        fn = make_window_context(tok, 510, 256)
    elif mode == "e5_trunc":
        fn = make_window_context(tok, 510, 128, trunc=True)
    else:
        raise SystemExit(f"unknown mode {mode}")
    C.context_span = fn
    out = os.path.join(P.DATA, mode)
    os.makedirs(out, exist_ok=True)
    sys.argv = [
        "build_folds.py",
        "--data", P.DATA_RAW,
        "--stage2", P.STAGE2,
        "--out", os.path.join(out, "folds"),
        "--neg-per-pos", "3",
        "--sib-prob", "0.5",
        "--seed", "13",
    ]
    import build_folds as BF
    BF.main()


def build_e7():
    out = os.path.join(P.DATA, "e7")
    copy_folds(os.path.join(P.FOLDS_BASE), os.path.join(out, "folds"))
    sys.path.insert(0, os.path.join(P.PROJ, "stage2", "code"))
    import rules as R  # noqa: E402

    docs = {}
    with open(os.path.join(P.DATA_RAW, "PatientPheX-train.jsonl"), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                docs[str(d["pmc_id"])] = d
    n = 0
    for fold in range(5):
        p = os.path.join(out, "folds", f"fold{fold}", "candidates.jsonl")
        rows = []
        with open(p, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                src = docs.get(str(d["pmc_id"]), {})
                text = C.rebuild_full_text(src.get("full_text", []))
                tagger = R.RuleTagger(src.get("full_text", []))
                for c in d["candidates"]:
                    proxy = dict(c, start=c["s"], end=c["e"])
                    tagged = tagger.tag(text, proxy)
                    for k in ("flags", "primary_reason", "section_type",
                              "passage_type", "note"):
                        c[k] = tagged.get(k)
                    n += 1
                rows.append(d)
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            for d in rows:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"[e7] tagged {n} candidates")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True,
                    choices=["base", "e3", "e5_win510s128", "e5_win510s256", "e5_trunc", "e7", "all"])
    args = ap.parse_args()
    if args.variant in ("base", "all"):
        copy_folds(P.FOLDS_BASE, os.path.join(P.DATA, "base", "folds"))
    if args.variant in ("e3", "all"):
        build_e3()
    if args.variant in ("e5_win510s128", "all"):
        build_e5("e5_win510s128")
    if args.variant in ("e5_win510s256", "all"):
        build_e5("e5_win510s256")
    if args.variant in ("e5_trunc", "all"):
        build_e5("e5_trunc")
    if args.variant in ("e7", "all"):
        build_e7()


if __name__ == "__main__":
    main()
