# Muon 优化器在生物医学命名实体识别中的适配与等价性检验

![Python](https://img.shields.io/badge/Python-3.9-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1%2Bcu124-EE4C2C?logo=pytorch&logoColor=white)
![Task](https://img.shields.io/badge/task-named%20entity%20recognition-4B8BBE)
![Verdict](https://img.shields.io/badge/B%20vs%20A-equivalent-brightgreen)

把 BioBERT 的优化器从 **AdamW** 换成 **Muon**（Newton–Schulz 正交化 + Nesterov 动量），
在生物医学全文表型概念识别任务上做**受控替换 + 等价性检验**，回答一个具体问题：

> **换掉优化器，会不会让模型变差？**

答案不是「差不多」这种模糊说法，而是：差异的 95% CI 完全落在**训练前**声明的等价边界
±1.0 F1 点之内，因此判定为**等价**——同时如实报告 15/15 对配对差全部为负，即 Muon 确实
略低，只是幅度小于实用边界。

- 数据集：PatientPheX / CHIP2026 子任务 1（生物医学全文表型概念识别，命名实体识别）
- 场景：六阶段实训第四阶段「创新改进」，前置为阶段三的候选重排序 + 边界修正主干
- 硬件：单卡 RTX 4060 Laptop 8 GB，79 次训练共约 5.7 GPU·h

## 0. 先说结论

| 臂 | 优化器 | n | F1 均值 | 说明 |
| --- | --- | --- | --- | --- |
| A | AdamW | 15 | **0.7240** | 基线，与阶段三逐字段对齐 |
| B | Muon（混合） | 15 | 0.7185 | 受控臂，仅优化器不同 |
| C | Muon，lr ×2 | 15 | 0.7231 | 调参臂，不参与受控结论 |
| D | Muon + Ridge | 15 | 0.7186 | 任务书附加消融 |

**B − A：Δ = −0.00549，95% CI [−0.00690, −0.00423]，n = 15（5 折 × 3 种子），
bootstrap 10000 次，δ = 0.0100 预注册 → 判「等价」。**

这三个数字要一起看：Δ 为负说明 Muon 确实略低；CI 上界 −0.0042 离 0 有距离，说明差异真实
存在而非噪声；但整个 CI 都在 ±δ 内，说明这个差距在实用意义上可以忽略。

### 为什么不用 p 值

p 值只能回答「有没有差异」，不能回答「差异够不够小」。样本量一涨，任何微小差异都会显著；
样本量一小，真差异也测不出来。所以本仓库**不用**「差异不显著」「提升 X 点」这类写法，
改用等价性检验（TOST 思路）：先声明 δ，再看 CI 是否完全落在 [−δ, +δ] 内，三态判定
（等价 / 不等价 / 未能判定），且 δ 不允许事后调整。规则写在 [`PLAN.md`](PLAN.md)，
早于任何 15 对数据落盘。

## 1. 受控变量：只改优化器

除优化器外的每一项（数据、折划分、编码、模型结构、损失主项、batch/accum、warmup、clip、
阈值、评测口径）都与阶段三逐字段对齐，A/B 两臂只在优化器上不同。

| 臂 | 优化器 | encoder 2D 矩阵（84.93M） | embedding / LayerNorm / bias / 两个头 | 正则 | 用途 |
| --- | --- | --- | --- | --- | --- |
| A | AdamW | AdamW | AdamW | wd=0.01（decoupled） | 基线 |
| B | Muon（混合） | **Muon** | AdamW | wd=0.01（Muon 内置） | 受控臂 |
| C | Muon，lr ×2 | **Muon** | AdamW | 同 B | 调参臂 |
| D | Muon + Ridge | **Muon** | AdamW | wd=0.01 + λ·Σ‖W‖²（头） | 附加消融 |

Muon 只作用于 2D 矩阵参数，覆盖 **84,934,656 / 108,314,884 = 78.4%** 的可训参数
（12 层 × 6 个矩阵 = 72 个张量）。Embedding、LayerNorm、bias、分类头与 CRF 转移矩阵
仍走 AdamW——这是 Muon 论文的适用范围限制，不是偷懒。

## 2. Muon 实现要点

```
M_t   = μ·M_{t-1} + g_t                       μ = 0.95（Nesterov）
O_t   = NewtonSchulz5(μ·M_t + g_t)            a=3.4445, b=-4.7750, c=2.0315
W_t   = W_{t-1} − lr·( 0.2·O_t·√max(A,B) + wd·W_{t-1} )
```

- **更新尺度对齐**：`0.2·√max(A,B)` 把 rms(ΔW)/lr 对到 AdamW 的 0.2~0.4 区间，
  768 维取 5.542、3072×768 取 11.085，因此可以直接复用 AdamW 调好的 lr=2e-5 / wd=0.01，
  不需要为 Muon 单独扫 lr（这是「受控」的前提）。
- **NS 5 步足够**：论文实测 N=10 正交化更准但性能无增益；本项目复现同一结论——`cond=4`
  的输入下 5 步即锁定条件数 1.664，10 步不变，单步却贵 66%。
- **NS 谱不收敛到 1**：quintic 的不动点 σ≈0.868 处 |f′(σ)|=1.58>1，该点不稳定，轨道进入
  2-周期，谱落在 σ∈[0.68, 1.13] 的双簇吸引子上（σstd≈0.19、cond 1.664），5 步到 80 步
  恒定。所以「NS 输出近似正交」只在输入谱本身已正交时成立（实测 σstd 2.8e-07），
  真实梯度尺度下达不到 1e-2——本仓库如实报告实测值，不宣称达标。
- **必须带 weight decay**：不加时权重 RMS 会缓慢发散，曲线前 20% 步看似正常、后段掉点，
  是最容易被误判成「Muon 不行」的坑。本任务每折约 1250 步，实测 λ=0 不复现该现象
  （A +0.0023 / B −0.0007），因此把它写成**设置依据**而不是观察到的现象。
- **NS 在 fp32 下算**，autocast 只影响前向；bf16 路径不需要 GradScaler，
  fp16 路径由 `HybridOptimizer.param_groups` 暴露全部参数供 scaler 检查与 unscale。
- `HybridOptimizer` 必须继承 `torch.optim.Optimizer`（`LRScheduler` 有 `isinstance` 硬校验）。

## 3. 与 LoRA / CRF 的兼容性

Muon 要求参数是 2D 矩阵，而 LoRA 的 A/B 因子与 CRF 的转移矩阵也是 2D，能不能直接塞进去？
实测结论（详见报告 §8）：

- **LoRA r=8 进 Muon**：不报错、不 NaN，但奇异值被压到 1.18–1.54（AdamW 下是 2.3–9.95）。
  原因是 NS 把低秩因子的谱也归一化了，等效缩放掉一个量级，lr 需要重新标定。
- **CRF 5×5 转移矩阵进 Muon**：loss 略好，但条件数 91.7 vs AdamW 的 28.6，谱更不平，
  反而更差。小矩阵本就没有「谱病态」问题，NS 在这里不带来收益。
- **bf16 的风险点不在梯度而在更新**：bf16 autocast 下梯度余弦 0.998 看起来没问题，
  但更新 O_t 的余弦掉到 0.9745、增量相对误差 22.5%（fp32 为 1.000000 / 2.09e-04）。
  **只报梯度余弦会掩盖更新层的误差**——这是实现时最容易漏的一层。

## 4. 固定量（可复现性）

- 种子：13 / 7 / 23（5 折 × 3 种子 = 15 对）
- `cudnn.benchmark=False` + `cudnn.deterministic=True` + `use_deterministic_algorithms(warn_only)`
- dtype：bf16 autocast（四臂相同）；`allow_tf32=False` 保证 NS 的 fp32 迭代数值稳定
- NS dtype：全程 fp32（79 个 run 中唯一 bf16 的是 `muon_nsbf16` 效率对照臂）
- batch=16、accum=2、max_len=384、term_max=64、epochs=2、lr=2e-5、wd=0.01、warmup=0.1、clip=1.0
- 参数覆盖断言：`build_optimizers` 校验「优化器覆盖全部可训参数且无重复分组」，不满足直接抛错

## 5. 仓库结构

```
.
├─ README.md                 本文件
├─ PLAN.md                   预注册：δ=0.0100、配对单位 n=15、三态判定规则
├─ requirements.txt          环境（torch 2.5.1+cu124 等）
├─ code/                     14 个脚本
│  ├─ muon.py                NS5 + Muon + HybridOptimizer + 参数分区
│  ├─ ridge.py               耦合 L2（scope / reduce 可选）
│  ├─ train_exp4.py          单次训练，写 metrics.json
│  ├─ run_exp4.py            波次编排（w0/w1/w2/probe），断点续跑
│  ├─ equivalence.py         bootstrap CI + 三态判定 + 折×种子方差分解
│  ├─ report.py              报告生成器（9 章 + 附录 + 3 图）
│  ├─ verify_muon.py         T1–T6 工程校验
│  ├─ probe_compat.py        T7 真实 BioBERT 复合反传
│  ├─ probe_crf_lora.py      T8 BiLSTM-CRF / T9 LoRA
│  ├─ prepare_data.py        拼回资源并重建 5 折
│  ├─ paths.py / viz.py / md_to_docx.py / slim_runs.py
├─ report/
│  ├─ exp4_report.md         报告正文（与 docx / pdf 同源）
│  ├─ 实验四_Muon适配_报告.docx / .pdf
│  ├─ equivalence.md / .json 15 对判定 + 方差分解
│  ├─ verify_result.json     T1–T6 原始输出
│  ├─ compat_t7*.json        T7 三档精度对照
│  ├─ compat_t8_t9.json      T8 / T9
│  └─ figs/                  3 张图（svg + png）
├─ DELIVERY.md               交付说明：条款对应表、踩过的坑、修掉的 bug
├─ runs/                     79 个 run（每个含 metrics.json + train_log.csv，本地生成）
```

`runs/<tag>/metrics.json` 是报告里每个数字的**原始出处**：可据此重算全部统计，
不需要原始金标，也不需要 GPU。按仓库 `CONTRIBUTING.md` §2，训练产物不入库
（`runs/` 已在 `.gitignore` 中排除），入库的是**结论性证据**
[`report/equivalence.json`](report/equivalence.json)：15 对配对差、bootstrap CI 与三态判定
都在里面，`code/equivalence.py` 读它即可复算。需要逐步日志时用
`code/train_exp4.py` 重跑对应臂即可。

## 6. 复现

```powershell
# 0) 环境（Python 3.9 + torch 2.5.1+cu124）
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

# 1) 判定 + 报告：纯 CPU，只读 runs/*/metrics.json，约 10 秒
.venv\Scripts\python.exe code\equivalence.py
.venv\Scripts\python.exe code\report.py
.venv\Scripts\python.exe code\md_to_docx.py --md report\exp4_report.md --out report\实验四_Muon适配_报告.docx
```

上面三步跑完，`report/exp4_report.md` 与本仓库内的版本**逐行相同**（275 行 0 差异），
`equivalence.json` 逐字段相同。这是本仓库可复现性的最小验证。

完整重训（需要数据与 GPU）：

```powershell
# 2) 拼数据 + 重建 5 折（--src-root 指向你自己的数据根目录）
.venv\Scripts\python.exe code\prepare_data.py --src-root "<DATA_ROOT>"

# 3) 工程验证（6/6 通过再训练）
.venv\Scripts\python.exe code\verify_muon.py --real-model 1

# 4) 训练（已完成自动跳过）
.venv\Scripts\python.exe -u code\run_exp4.py --stage w0
.venv\Scripts\python.exe -u code\run_exp4.py --stage w1 --seeds 13 7 23
```

模型权重放 `models/biobert-v1.1/`（config.json + vocab.txt + pytorch_model.bin）；
缺失时自动回退 HF 名称，国内需设 `HF_ENDPOINT=https://hf-mirror.com`。

## 7. 训练构成（79 个 run）

| 组 | 臂 | run 数 | 说明 |
| --- | --- | --- | --- |
| 主表 | A / B / C / D | 15 × 4 = 60 | 5 折 × 3 种子 |
| lr 三档 | B lr×0.5 / C(=×2) | 5 / 15 | ×0.5 只跑 s13 五折 |
| 效率 | B NS=10 / B NS bf16 | 2 / 1 | 单步耗时对照 |
| Ridge 三档 | D λ=0.01 / 0.1 / 1.0 | 2 / 15 / 2 | λ=0.1 即 D 臂 |
| 探测档 | A/B wd=0、A/B warmup 5%·20%、Bfro | 7 | 各 1 次（fold0/s13），只作因果归因 |

## 8. 已知限制

1. **候选召回封顶**：候选 cover 0.686 决定 strict recall 上限，0.686 以上优化器无能为力；
   以下仍可推动（实测 Muon 的 recall 随 lr 0.6281→0.6441→0.6522 单调上升）。
   要把「上限」与「当前值离上限还有距离」分开写。
2. **2 epoch**：1 epoch 后已开始过拟合，Muon 的收敛优势在这个预算下会被压缩。
3. **探测档只有单折单种子**：wd=0、warmup、Bfro 三组都只有 fold0/s13，只能作因果归因，
   不作统计判定。
4. **Ridge 只在头上**：encoder 作用域仍缺（需 mean 归一化，且会与 AdamW 的 decoupled wd 混淆归因）。

## 9. 数据与使用

- **不含原始数据**。PatientPheX / CHIP2026 的金标、文本、候选与折划分均未包含在仓库中，
  需自行向数据集发布方申请。
- **`runs/` 只保留聚合指标**：每个 `metrics.json` 含配置、loss/F1 曲线、混淆计数
  （tp/fp/fn）与错误分桶，**不含任何论文文本、实体字符串、HPO ID 或逐篇评测明细**；
  `best.pt` 与 `test_pred.jsonl` 未入库。
- **不含预训练权重**：`models/biobert-v1.1/` 需自行下载。
- 代码部分可自由参考用于学习；数据相关的一切权利归数据集发布方。

## 参考

- Jordan et al., *Muon: An optimizer for hidden layers in neural networks*
- Liu et al., *Muon is Scalable for LLM Training*（NS5 系数、0.2·√max(A,B) 缩放、Nesterov 动量）
- Loshchilov & Hutter, *Decoupled Weight Decay Regularization*（AdamW 的 wd 与之的区别）
