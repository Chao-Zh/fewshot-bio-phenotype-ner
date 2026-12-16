# 阶段六：推理、总结与交付

## 内容

- `code/infer_single.py`：单篇 PMC 全文推理，输出 char_start、char_end、surface、hpo_id、hpo_name、score、paragraph。
- `code/batch_infer.py`：批量推理 A 榜 20 篇与 B 榜 100 篇，共 120 篇无标注全文，写出原始预测与统计。
- `code/filter_scope.py`：保持原始输出不变，增量过滤到 HP:0000118 子图内 term，把子图内 alt_id 归并回主 ID，生成正式输出。
- 后处理包含置信阈值、否定过滤、同 span 重叠合并，以及子图范围过滤。

## 复现

```bash
export PATH="/d/conda3/envs/stage5/Library/bin:$PATH"
python code/infer_single.py --input <单篇.jsonl> --out <输出.json>
python code/batch_infer.py
python code/filter_scope.py
```

默认模型为阶段五 run `f0_biobert_D2_s13_s5_adamw`，阈值取该 run 的验证集调参值 0.45。候选来自阶段四 `stage2/output/lexicon.json` 的 ontology-only 词表，因此候选召回低于阶段五外推口径，这是未公开数据上的保守设置。

## 本次批量结果

原始输出保留在 `stage6/output/predictions.jsonl` 与 `batch_stats.json`。正式输出为 `predictions_subgraph.jsonl` 与 `batch_stats_subgraph.json`。

2026-12-16 现场运行 `filter_scope.py`，原始 5808 条预测全部已在 HP:0000118 子图内，子图外丢弃 0 条，alt_id 归并 0 条，去重 0 条，因此正式输出与原始输出计数一致。

| 项 | 值 |
| --- | --- |
| 文档数 | 120 |
| 模型 | f0_biobert_D2_s13_s5_adamw |
| 阈值 | 0.45 |
| 预测总数 | 5808 |
| 每篇均值 | 48.4 |
| 每篇中位数 | 45.0 |
| 每篇最大值 | 147 |
| 超过 80 篇数 | 13 |

超过 80 个表型的文档需要人工抽查，通常是规则失效或候选噪声。`stage6/output/` 已加入 `.gitignore`，不提交公共仓库。
