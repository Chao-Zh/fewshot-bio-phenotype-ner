# 阶段三代码导读

> 面向 PatientPheX / CHIP2026 子任务 1 六阶段实训 · **第三阶段：基准主干（候选重排序 + 边界修正）**。
> 只含**代码 + 说明**，不含原始数据与模型权重（受保密约束，需要单独获取）。

---

## 0. 30 秒看懂这个阶段在做什么

阶段二已经用词典把全文里「像表型的短语」全扫出来了（候选 span）。阶段三**不重新找实体**，只做两件事：

1. **判断这个候选对不对**：给定（候选 span + 它命中的 HPO term + 上下文），打分决定保留还是丢弃；
2. **修边界**：候选常常只是金标的子串（例如丢了前置修饰词），用两个 token 指针把边界收紧/外扩。

模型结构就是 `BERT + 二分类头 + start/end 两个指针头`，不是序列标注。

---

## 1. 数据流

```
PatientPheX-train.jsonl (80 篇，含全文段落 + 金标 span/ID)
        │
        │  common.load_train()
        │  ├─ rebuild_full_text(): 按段落 offset 拼回全文（段间补空格，不做 NFKC）
        │  └─ fold = 行序号 % 5
        ▼
build_folds.py  ── 对每一折 f 独立做一遍（5 折 × 5 次）
        │  ① 词表 = HPO 本体 + 【其余 4 折】金标 surface 的变体   ← 防泄漏的关键
        │  ② Aho-Corasick 多模式匹配（stage2/matcher.py）→ 重叠合并 → 候选
        │  ③ 打标签：候选与金标「有重叠 + term 一致」= 正例，否则负例
        │  ④ 边界扰动增强：把金标 span 砍成子串 / 外扩一个词，合成「近似候选」
        │  ⑤ 负采样 1:3：同父节点 hard negative + 同深度随机 term
        ▼
data/folds/fold{f}/{train,val,test}.jsonl  (pair 样本)
data/folds/fold{f}/candidates.jsonl        (候选 + 金标，供 E0 与错误分析)
data/folds/fold{f}/lexicon_fold.json       (该折词表)
        │
        │  dataset.PairEncoder.encode()
        ▼
[CLS] 候选所在句±1 … <ENT>候选原文</ENT> … [SEP] term 名称+同义词+定义 [SEP]
        │
        ▼
model.PairScorer  ──►  ① 二分类 logits (是否成立)
                       ② start/end 指针 logits（仅在候选 ±16 token 内）
        │
        ▼
train.py  2 epoch / lr 2e-5 / 等效 batch 32 / fp16 → 按 val F1 选最佳 epoch
        │
        ▼
evaluate.predict_rows() → decide()  （阈值 0.5 + 边界回写 + 去重）
        │
        ▼
runs/<tag>/metrics.json     ← strict F1 / P / R / bootstrap CI / 错误五分类 / E0
        │
        ▼
make_report.py → report/stage3_report.md（主表 + 配对 t 检验 + 结论）
```

---

## 2. 文件职责

| 文件 | 行数 | 职责 | 关键函数 / 类 |
| --- | --- | --- | --- |
| `common.py` | 162 | 全局常量、全文重建、金标解析、折划分、strict F1、bootstrap | `load_train` `rebuild_full_text` `gold_entities` `context_span` `prf` `bootstrap_ci` |
| `build_folds.py` | 258 | **最核心的数据构造**：每折重建词表 → 生成候选 → 造 pair（含边界增强/负采样） | `build_fold_lexicon` `label_candidates` `boundary_variants` `make_rows` |
| `dataset.py` | 231 | 输入编码：句子窗口、`<ENT>` 标记、term 描述 D0/D1/D2、长度分桶 | `PairEncoder.encode` `EncodedDataset` `BucketSampler` `term_text` |
| `model.py` | 70 | 模型与前向/损失 | `PairScorer` `boundary_mask` `loss_fn` |
| `train.py` | 239 | 单次训练 + 逐 epoch 验证 + 测试评测 + 落盘 | `main` `param_groups` `set_seed` |
| `evaluate.py` | 160 | 推理、候选决策、边界回写、指标与错误分类 | `predict_rows` `decide` `score_fold` `summarize` `e0_baseline` |
| `run_stage3.py` | 94 | 矩阵编排（折 × 主干 × 种子），**断点续跑** | `build_tasks` `main` |
| `make_report.py` | 200 | 汇总 10 份 metrics → 主表 / CI / 配对 t 检验 / 错误表 | `main` |
| `e0_baseline.py` | 56 | 阶段二 E0 基线（不训练，候选原样输出） | `main` |
| `stage2/code/hpo.py` | 267 | HPO 本体解析、surface 变体生成（阶段二的，直接复用） | `surface_variants` `build_lexicon` |
| `stage2/code/matcher.py` | 93 | Aho-Corasick 匹配 + 重叠合并（阶段二的，直接复用） | `build_automaton` `make_candidates` `merge_spans` |

> `stage2/` 是**运行必需**：`build_folds.py` 会 import 这两个模块，并读取 `stage2/output/` 下的
> `lexicon.json`（本体词表）与 `hpo_subgraph.json`（HP:0000118 子图）。这两个都是公开 HPO 本体派生的，不含金标。

---

## 3. 五个关键设计决策（评审时会被问）

### ① 为什么不用阶段二现成的 `candidates_train.jsonl`

阶段二正式词表 `lexicon_aug` 是**用全部 80 篇金标 surface 补出来的**（in-sample，候选覆盖 0.974）。
直接拿它训练+评测，F1 会虚高。所以本阶段对每一折 f 重建词表，只用**其余 4 折**的金标：

```python
# build_folds.py
lex_docs = [d for d in docs if d["_fold"] != f]     # 测试折金标完全不参与
lexicon  = build_fold_lexicon(lex_docs, onto_surfaces)
```

这是整个阶段三能否站住的前提，也是最容易被忽略的泄漏点。

### ② 为什么要有「边界扰动增强」

训练折的词表包含本折金标 surface，候选覆盖 0.97、边界几乎全对；
但外推时 cover 只有 0.686、overlap 0.767 —— **三成金标的候选只是子串**。
如果直接训练，模型几乎见不到「候选是子串」的样本，边界头学不到东西。
所以 `boundary_variants()` 人为造出「丢首词/丢末词/左右扩一词」的近似候选。

### ③ 为什么是 `pair` 样本而不是普通二分类

输入的 term 描述是变量（D0 名称 / D1 +同义词 / D2 +定义），同一候选可以配不同 term。
这让「定义感知」的消融（阶段五 E2）可以在不改模型结构的情况下直接换输入。

### ④ `<ENT>` 标记为什么是动态加的

BioBERT / PubMedBERT 的词表里**没有** `[unused*]` 占位 token。
所以 `dataset.PairEncoder.__init__` 里 `add_special_tokens({"additional_special_tokens": ["<ENT>", "</ENT>"]})`，
模型侧再 `resize_token_embeddings(len(tokenizer))` 扩两行。**新建模型时必须做这一步，否则 index out of range。**

### ⑤ 边界指针为什么要 `posmap`

序列里插了两个标记 token，导致「序列位置」≠「上下文 token 下标」。
`PairEncoder.encode()` 返回 `posmap`（每个序列位置 → 上下文 token 下标，标记位为 -1），
`evaluate.predict_rows()` 靠它把指针位置换算回字符 offset。**这里错过一次，F1 会莫名其妙掉 10 个点。**

---

## 4. 运行顺序与耗时（RTX 4060 Laptop 8GB 实测）

| 步骤 | 命令 | 耗时 | 产出 |
| --- | --- | --- | --- |
| 0 | 把 `PatientPheX-train.jsonl`、`hp.obo` 放进 `data/raw/` | 1 分钟 | 数据就位 |
| 0' | `pip install -r requirements.txt` | 10 分钟（含 2.5 GB CUDA torch） | 环境 |
| 1 | `python code\build_folds.py` | ~3 分钟 | `data/folds/fold{0-4}/` |
| 2 | `python -u code\run_stage3.py --models biobert pubmedbert --seeds 13 --desc D2 --boundary 1 --epochs 2 --batch 16 --accum 2 --max-len 384 --term-max 64` | 10 次 ≈ 60 分钟 | `runs/<tag>/metrics.json` |
| 3 | `python code\make_report.py` | 5 秒 | `report/stage3_report.md` |
| 附 | `python code\e0_baseline.py` | 10 秒 | E0 基线（也可从 metrics.json 的 `e0` 字段读） |

`run_stage3.py` 是**断点续跑**的：`runs/<tag>/metrics.json` 存在就跳过，中断后重跑同一条命令即可。

---

## 5. 六个坑（我踩过，已修）

1. **8 GB 显存会被打满**：batch 32 + max_len 512 时显存 7.7/8.2 GB，Windows 开始分页，
   GPU 显示 100% 但吞吐掉 3 倍（0.13 s/step → 0.75 s/step），日志看起来像卡死。
   解法：batch 16 + 梯度累积 2（等效 batch 32）、max_len 384、term_max 64、`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。
2. **`span_only()` 曾用全局 tp 当局部 tp**，算出负数 F1。已修，逻辑是逐篇局部计数。
3. **验证折的词表含它自己的金标**（因为词表用的是「除测试折外」全部文档），所以 val F1 偏高（~0.86），
   **只能用来选 epoch / 阈值，不能当结果报**。主表一律用 test。
4. **`make_report.py` 的 Gate 判据**：用「5 折逐折为正 + 配对 t 检验 p<0.05」，不是「绝对 F1 的 CI 下界 > E0」。
   后者衡量的是模型绝对水平的波动，会误判。
5. **阶段二 `requirements.txt` 里的 `pyahocorasick==2.3.1` 在 PyPI 上不存在**，最高 2.2.0。
6. **`microsoft/medbert-base-uncased` 在 HuggingFace 上 404**，已用 PubMedBERT 替代（同为生物医学 BERT-base）。

---

## 6. 结果数字从哪来

| 想要 | 看哪 |
| --- | --- |
| 单次训练的 F1/P/R | `runs/<tag>/metrics.json` → `test.thr0.5` |
| 同折 E0 基线 | 同上 → `e0` |
| 逐篇 tp/fp/fn（复算 CI） | 同上 → `test.thr0.5.per_doc` |
| 错误五分类 | 同上 → `test.thr0.5.errors` |
| 5 折汇总、显著性 | `report/stage3_report.md` §3 |
| 每折候选覆盖诊断 | `data/folds/folds_summary.json` |

主表口径：**entity-level strict F1**（span 起止 + HPO ID 同时正确才算命中，一对一匹配），
文档级 5 折，阈值固定 0.5，5 折 × 2 主干。

---

## 7. 如果要接着做阶段四 / 阶段五

**阶段四（AdamW → Muon）**

- 改 `train.py` 的优化器构造处（`param_groups()` 之后）；
- 只把 `PairScorer.encoder` 里的矩阵参数（attention 的 Q/K/V/O、FFN 的 3072×768 与 768×3072）交给 Muon，
  embedding / LayerNorm / `cls_head` / `start_head` / `end_head` 继续 AdamW；
- 学习率按 `0.2·√max(A,B)` 缩放（768 维取 ≈5.54，3072×768 取 ≈11.09）；
- 建议先加 `--optimizer` 参数，默认 `adamw`，保证阶段三结果可复现。

**阶段五（评测与消融 E0–E7）**

- 折划分、strict F1、bootstrap、错误五分类已在 `evaluate.py` 固化，直接复用；
- 补 3 种子只需改 `run_stage3.py --seeds 13 42 2024`（已有的自动跳过）；
- E2（D0/D1/D2）用 `--desc` 扫，E4（边界头）用 `--boundary 0`，都已参数化；
- E3（随机负例 vs 同父 hard negative）需要改 `build_folds.py` 的 `--sib-prob`，并重建数据。

---

## 8. 交付边界

| 内容 | 在不在本包 | 说明 |
| --- | --- | --- |
| 代码 | ✅ | 9 个阶段三脚本 + 2 个阶段二依赖模块 |
| 本体资源 | ✅ | `stage2/output/lexicon.json`、`hpo_subgraph.json`（由公开 HPO 本体构建，**不含金标**） |
| 说明文档 | ✅ | 本导读 + README + requirements |
| 原始数据 `PatientPheX-*.jsonl` / `hp.obo` | ❌ | 保密，单独取 → 放到 `data/raw/` |
| 中间数据 `data/folds/` | ❌ | 由金标派生，`build_folds.py` 可重建（3 分钟） |
| 模型权重 `runs/*/best.pt` | ❌ | 4.1 GB，阶段四/五要重训，无需传 |
| 指标 `runs/*/metrics.json` | ⚠️ 只附 1 份示例 | 其余在阶段三交付包里 |

