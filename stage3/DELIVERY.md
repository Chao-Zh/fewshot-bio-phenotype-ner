# 阶段三交付说明

> 六阶段实训第三阶段：**基准主干（候选重排序 + 边界修正）**。
> 输入是阶段二产出的候选 span，本阶段只做两件事：判断「(候选, HPO term) 是否成立」+ 把候选边界修正到金标粒度。

## 一句话结论

在**文档级 5 折、每折词表只用其余 4 折金标重建**的外推口径下，BioBERT / PubMedBERT 把 entity-level strict F1
从阶段二 E0 的 **0.7068** 抬到 **0.7253 / 0.7273**：

- 5 折逐折全为正，PubMedBERT 逐折配对 t 检验 **t=4.50，p=0.0108**；
- 增益几乎全部来自 **precision**（0.71 → 0.82），**recall 基本不动**（0.63 → 0.65）；
- 原因是候选召回封顶（测试折 cover 0.686 / overlap 0.767 / strict 0.670）：
  378 个漏抽里 265 个是「候选根本没命中」，重排序救不回来。

**结论：主干有效，但天花板由阶段二候选召回决定，不在编码器。**

## 主表（可直接引用）

文档级 5 折，entity-level strict F1，阈值固定 0.5：

| 折 | E0 阶段二基线 | BioBERT | PubMedBERT |
| --- | --- | --- | --- |
| fold0 | 0.6687 | 0.6991 | 0.7034 |
| fold1 | 0.7029 | 0.7117 | 0.7114 |
| fold2 | 0.7128 | 0.7283 | 0.7387 |
| fold3 | 0.7101 | 0.7408 | 0.7296 |
| fold4 | 0.7395 | 0.7464 | 0.7535 |
| **均值** | **0.7068** | **0.7253** | **0.7273** |
| 相对 E0 | — | **+1.85** | **+2.05** |

## 怎么跑

```bash
pip install -r stage3/requirements.txt
# CUDA 版 torch 不在 PyPI：pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124

# 1) 生成 HPO 本体资源（仓库里不存 12 MB 的中间 json）
python stage2/code/hpo.py --obo data/raw/hp.obo --out stage2/output

# 2) 建折数据：每折重建词表 → 候选 → pair，约 3 分钟
cd stage3 && python code/build_folds.py

# 3) 训练 + 评测（断点续跑，已完成的自动跳过），10 次约 60 分钟
python -u code/run_stage3.py --models biobert pubmedbert --seeds 13 --desc D2 \
    --boundary 1 --epochs 2 --batch 16 --accum 2 --max-len 384 --term-max 64

# 4) 汇总报告
python code/make_report.py
```

数据放 `data/raw/`（`PatientPheX-train.jsonl` + `hp.obo`），已被根目录 `.gitignore` 屏蔽。

## 引用数字时的三个坑

1. **不要引用 val 的 ~0.86**：val 折词表包含它自己的金标 surface（in-sample），只用于选 epoch/阈值。
2. **不要引用阶段二的 0.974 候选召回**：那是用全部 80 篇金标补词表的 in-sample 值；外推是 cover 0.686 / overlap 0.767。
3. **主表阈值固定 0.5**，没有在 test 上调参；`metrics.json` 里的 `thr_tuned` 只作敏感性分析。

## 与 PDF 默认值的差异（需在报告中说明）

| 项 | PDF | 实际 | 原因 |
| --- | --- | --- | --- |
| 主干 2 | `microsoft/medbert-base-uncased` | PubMedBERT | 该模型在 HF 上 404，不存在 |
| epoch | 5 | 2 | 1 epoch 后 train loss 已 0.6，第 2 epoch 掉到 0.15 以下并过拟合 |
| max_len | 512 | 384 | 8 GB 显存下 512 会打满、Windows 分页，吞吐掉 3 倍 |
| 种子 | 3 | 1（seed 13） | 时间预算；脚本支持直接补跑 |

## 给阶段四 / 阶段五

- **阶段四（Muon）**：只替换 `code/model.py::PairScorer.encoder` 的矩阵参数（attention Q/K/V/O 与 FFN 的
  3072×768、768×3072），embedding / LayerNorm / 分类头 / 边界头继续 AdamW；lr 按 `0.2·√max(A,B)` 缩放
  （768 维取 ≈5.54，3072×768 取 ≈11.09）；建议加 `--optimizer` 参数，默认 adamw 保证可复现。
- **阶段五（消融）**：折划分、strict F1、bootstrap、错误五分类已在 `code/evaluate.py` 固化；
  补种子用 `--seeds 13 42 2024`，E2 用 `--desc D0/D1/D2`，E4 用 `--boundary 0`，都已参数化。

## 目录

```
stage3/
├── README.md            方法与结果（英文）
├── DELIVERY.md          本文件
├── requirements.txt
├── .gitignore
├── code/                9 个脚本：建数据 / 编码 / 模型 / 训练 / 评测 / 编排 / 报告
└── docs/CODE_GUIDE.md   代码导读：数据流、5 个设计决策、6 个坑
```

## 保密

`code/`、`docs/`、本文件只有代码与聚合数字；`data/`、`runs/*/test_pred.jsonl`、模型权重均由金标派生，
已被 `.gitignore` 屏蔽，不要提交。
