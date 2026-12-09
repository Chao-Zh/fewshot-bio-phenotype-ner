# 阶段五：训练评估与消融

> 预注册协议见 `PLAN.md`。所有输出目录都在 `.gitignore` 中，不进公共仓库。

## 环境

conda 环境 `stage5`，从本机已有的 `spsmuon` 环境克隆，Python 3.11.18，torch 2.14.1+CUDA，transformers 4.46.3，pyahocorasick 2.2.0。阶段四使用 torch 2.5.1，因此阶段五先补跑 15 次同环境 A 臂作为消融参照。

```bash
conda activate stage5
python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple transformers==4.46.3 tokenizers==0.20.3 huggingface_hub==0.26.2 pyahocorasick==2.2.0
```

BioBERT v1.1 权重来自 DMIS Lab 官方仓库 `dmis-lab/biobert-v1.1`，放在 `stage4/models/biobert-v1.1/`。官方 GitHub Release 资产在本机下载中断，官方站 `nlp.dmis.korea.edu` 不可达，因此使用该官方 HF 仓库的 PyTorch 转换版。

## 数据

`stage4/data/raw/` 与 `stage4/data/folds/` 已由 `PatienPheX.zip` 和 `hp.obo` 重建。阶段五在 `stage5/data/` 下生成折变体：

```bash
python code/build_variants.py --variant all
```

变体包括 base、e3、e7、e5_win510s128、e5_win510s256、e5_trunc。

## 训练

```bash
python code/run_stage5.py --dry-run 1
python code/run_stage5.py
```

默认补跑同环境 A 臂、E2、E3、E4、E7、E5 共 9 臂，每臂 5 折乘 3 种子，合计 135 次 run。脚本会跳过已有 `metrics.json` 的 run。

## 汇总与扩展指标

```bash
python code/predict_extended.py
python code/aggregate.py
```

`predict_extended.py` 在 `stage5/predictions/` 落盘逐样本预测，字段包括 char_start、char_end、surface、hpo_id、hpo_name、branch、score，并计算 HPO 映射准确率与分支 F1。`aggregate.py` 输出 `stage5/report/stage5_report.md`、`stage5_summary.json` 和 `error_distribution.svg`。

## 脱敏

阶段四 `runs/*/metrics.json` 的 `model` 字段已由原交付机绝对路径改为 `models/biobert-v1.1`。原始 `stage4_muon.zip` 保持只读，可用于回溯。
