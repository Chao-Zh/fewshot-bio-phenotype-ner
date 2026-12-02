# Stage-3 Baseline: Candidate Reranking + Boundary Correction for Biomedical Phenotype NER

> PatientPheX / CHIP2026 Subtask-1 · Six-stage practice project, **Stage 3**.
> Stage 2 already produced candidate spans with a dictionary-based matcher; this stage does **not** re-detect entities.
> It only (1) decides whether a `(candidate span, HPO term)` pair holds, and (2) corrects the span boundary.

## What this stage does

```
[CLS] sentence±1 around the candidate, with <ENT>…</ENT> markers [SEP] term name + synonyms + definition [SEP]
                                      │
                          BERT encoder ──┬── binary head   (is this pair correct?)
                                         └── start/end token pointers (snap the span to gold granularity)
```

Two backbones, identical structure/hyper-parameters/data, only the pre-trained weights differ:
**BioBERT v1.1** vs **PubMedBERT**. The second one replaces `microsoft/medbert-base-uncased`,
which does not exist on HuggingFace (HTTP 404).

## Results

Document-level 5-fold cross-validation. **Every fold rebuilds its lexicon from the *other* four folds'
gold surfaces**, so the test fold's gold never touches candidate generation.

Metric: entity-level **strict F1** (span start/end *and* HPO ID must both match, one-to-one), threshold fixed at 0.5.

| Fold | E0 (Stage-2 baseline) | BioBERT | PubMedBERT |
| --- | --- | --- | --- |
| fold0 | 0.6687 | 0.6991 | 0.7034 |
| fold1 | 0.7029 | 0.7117 | 0.7114 |
| fold2 | 0.7128 | 0.7283 | 0.7387 |
| fold3 | 0.7101 | 0.7408 | 0.7296 |
| fold4 | 0.7395 | 0.7464 | 0.7535 |
| **mean** | **0.7068** | **0.7253** | **0.7273** |
| gain | — | **+1.85** | **+2.05** |

- All five folds improve; paired t-test on PubMedBERT vs E0: **t = 4.50, p = 0.0108**.
- The gain is almost entirely **precision** (0.71 → 0.82); recall barely moves (0.63 → 0.65).
- Why: candidate recall caps the task (cover 0.686 / overlap 0.767 / strict 0.670 on held-out folds).
  Of 378 misses per fold, 265 have no candidate at all — no reranker can recover them.
  **Conclusion: the backbone helps, but the ceiling is set by Stage-2 candidate recall, not by the encoder.**

## Quick start

```bash
pip install -r requirements.txt
# CUDA torch is not on PyPI:
#   pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
```

Download the two backbones into `models/`:

```python
from transformers import AutoModel, AutoTokenizer
for name, local in [("dmis-lab/biobert-v1.1", "models/biobert-v1.1"),
                    ("microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext", "models/pubmedbert")]:
    AutoTokenizer.from_pretrained(name).save_pretrained(local)
    AutoModel.from_pretrained(name).save_pretrained(local)
```

Put the dataset into `data/raw/` (`PatientPheX-train.jsonl` + `hp.obo`), build the ontology resources once,
then run:

```bash
python stage2/code/hpo.py --obo data/raw/hp.obo --out stage2/output   # ~1 min, generates the HPO subgraph + lexicon
python code/build_folds.py                 # ~3 min: per-fold lexicon → candidates → pairs
python -u code/run_stage3.py --models biobert pubmedbert --seeds 13 --desc D2 \
    --boundary 1 --epochs 2 --batch 16 --accum 2 --max-len 384 --term-max 64
python code/make_report.py                 # main table + CI + paired test
```

`stage2/output/` is generated, not committed: `lexicon.json` and `hpo_subgraph.json` are ~12 MB together
and can be rebuilt from the public HPO release at any time.

`run_stage3.py` is resumable: any run that already has `runs/<tag>/metrics.json` is skipped.

## Layout

```
code/
├── common.py        # full-text rebuild, gold parsing, fold split, strict F1, bootstrap
├── build_folds.py   # per-fold lexicon → candidates → pair construction (boundary aug + negatives)
├── dataset.py       # input encoding (<ENT> markers, D0/D1/D2 term descriptions, bucketing)
├── model.py         # PairScorer: encoder + binary head + boundary pointer heads
├── train.py         # one (fold, backbone, seed) run
├── evaluate.py      # prediction decoding, boundary write-back, metrics, error taxonomy
├── run_stage3.py    # experiment matrix, resumable
├── make_report.py   # aggregation → report/stage3_report.md
└── e0_baseline.py   # Stage-2 no-learning baseline on the same folds/candidates
stage2/code/         # reused Stage-2 modules (HPO ontology parsing, Aho-Corasick matcher)
docs/CODE_GUIDE.md   # deeper walkthrough: data flow, design decisions, pitfalls
```

## Design notes

1. **No lexicon leakage.** Stage 2's shipped lexicon was augmented with *all* 80 training documents,
   which inflates candidate recall to 0.974 in-sample. This stage rebuilds it per fold, from the other
   four folds only, so the reported numbers are genuinely out-of-fold.
2. **Boundary augmentation.** On training folds the lexicon covers its own gold (0.97), so the model
   would never see a "candidate is a substring of gold" case — yet that is 30% of the test distribution
   (cover 0.686 vs overlap 0.767). `boundary_variants()` synthesises such near-misses.
3. **Pair formulation.** The term description is an input variable (D0 name / D1 +synonyms / D2 +definition),
   so the "definition-aware" ablation needs no model change.

## Data, privacy & license

The PatientPheX dataset is governed by a confidentiality agreement and is **not** included here.
This repository contains **code and documentation only**:

- no article text, no annotations, no candidate spans, no predictions, no model checkpoints;
- no author names, emails, local paths, hostnames or machine identifiers;
- the numbers in the results table are **aggregate metrics only** (F1 per fold, counts), with no text or IDs.

Anything derived from the gold annotations — `data/`, `runs/`, `run*/test_pred.jsonl`, `*.jsonl`, `hp.obo`,
`best.pt` — is blocked by `.gitignore` and must never be committed. If you fork this and run it locally,
keep those directories outside the repository or ignore them.

The code is released for reference/coursework; no license is granted for the dataset itself.

## Known environment pitfalls

- 8 GB VRAM: batch 32 × max_len 512 fills the card (7.7/8.2 GB) and Windows starts paging; throughput
  drops ~3× while GPU still reads 100%. Use batch 16 + grad-accum 2, max_len 384.
- `pyahocorasick==2.3.1` does not exist on PyPI (max 2.2.0).
- BioBERT / PubMedBERT vocabularies have no `[unused*]` tokens; the `<ENT>` markers are added at runtime
  and the embedding matrix is resized accordingly.
