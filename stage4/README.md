# 实验四：AdamW → Muon 优化器替换与适配（工程说明）

> PatientPheX / CHIP2026 子任务 1（生物医学全文表型概念识别）· 六阶段实训第四段。
> 前置：阶段三基准主干（候选重排序 + 边界修正）。

## 0. 一句话定位

**把优化器替换设计成受控变量，而不是叠加创新。** 除优化器外的每一项（数据、折划分、编码、
模型结构、损失主项、batch/accum、warmup、clip、阈值、评测口径）都与阶段三逐字段对齐，
A/B 两臂只在优化器上不同。

因此结论按预注册口径写：**「在 BioBERT 微调规模下，Muon 相对 AdamW 的差异，其 95% CI 完全
落在预设等价边界内」**，而不是「Muon 提升 X 个点」。

## 1. 四臂设计

| 臂 | 优化器 | encoder 2D 矩阵（84.93M） | embedding / LayerNorm / bias / 两个头 | 正则 | 用途 |
| --- | --- | --- | --- | --- | --- |
| A | AdamW | AdamW | AdamW | wd=0.01（decoupled） | 基线 |
| B | Muon（混合） | **Muon** | AdamW | wd=0.01（Muon 内置） | 受控臂 |
| C | Muon，lr ×2 | **Muon** | AdamW | 同 B | 调参臂，不参与受控结论 |
| D | Muon + Ridge | **Muon** | AdamW | wd=0.01 + λ·Σ‖W‖²（头） | 任务书第 3 条，附加消融 |

Muon 覆盖 **84,934,656 / 108,314,884 = 78.4%** 的可训参数（12 层 × 6 个矩阵 = 72 个张量）。

## 2. Muon 实现要点（对齐 *Muon is Scalable for LLM Training*）

```
M_t   = μ·M_{t-1} + g_t                       μ = 0.95（Nesterov）
O_t   = NewtonSchulz5(μ·M_t + g_t)            a=3.4445, b=-4.7750, c=2.0315
W_t   = W_{t-1} − lr·( 0.2·O_t·√max(A,B) + wd·W_{t-1} )
```

- **必须带 weight decay**：不加时权重 RMS 会缓慢发散，曲线前 20% 步看似正常、后段掉点，
  是最容易被误判成「Muon 不行」的坑。本任务每折约 1250 步，实测 λ=0 不复现该现象
  （A +0.0023 / B −0.0007），因此报告把它写成**设置依据**而不是观察到的现象。
- **更新尺度对齐**：`0.2·√max(A,B)` 把 rms(ΔW)/lr 对到 AdamW 的 0.2~0.4 区间，
  768 维取 5.542、3072×768 取 11.085，因此可以直接复用 AdamW 调好的 lr=2e-5 / wd=0.01。
- **NS 5 步**：论文实测 N=10 正交化更准但性能无增益；本地 T1 复现同一结论
  （cond=4 输入下 5 步即锁定条件数 1.664，10 步不变，单步却贵 66%）。
- **NS 在 fp32 下算**，autocast 只影响前向；bf16 路径不需要 GradScaler，
  fp16 路径由 `HybridOptimizer.param_groups` 暴露全部参数供 scaler 检查与 unscale。
- `HybridOptimizer` 必须继承 `torch.optim.Optimizer`（`LRScheduler` 有 `isinstance` 硬校验）。

## 3. Ridge 与 weight decay 的区别（报告要能答这一问）

AdamW 的 WD 是 **decoupled** 的（`p *= 1−lr·wd`），不进入梯度；Muon 的更新是 **谱归一化** 的，
幅度 ≈ `0.2·lr·√max(A,B)`，与当前梯度大小基本解耦 —— 抗噪，但也**无法自适应缩小无用方向**。
D 臂把 `λ·Σ‖W‖²` 作为 **coupled L2 惩罚加进 loss**（梯度 2λW），补上这个自适应收缩。

λ 的量级依赖 scope（代码里显式区分，避免网格踩空）：

- `scope=head`（默认）：cls/start/end 头共 ~2.4k 元素，`reduce=sum`，λ≈0.1；
- `scope=muon`：84.93M 元素，必须 `reduce=mean`，λ≈10；
- `scope=all`：介于两者之间。

实测三档（0.01 / 0.1 / 1.0）相对 B 的变化为 +0.0008 / −0.0001 / −0.0008，全在噪声内
→ 该先验在 0.59M 的分类头上不构成有效正则，过拟合位点不在头部。

## 4. 固定量（可复现性）

- 种子：13 / 7 / 23（5 折 × 3 种子 = 15 对）
- `cudnn.benchmark=False` + `cudnn.deterministic=True` + `use_deterministic_algorithms(warn_only)`
- dtype：bf16 autocast（四臂相同）；`allow_tf32=False` 保证 NS 的 fp32 迭代数值稳定
- NS dtype：全程 fp32（79 个 run 中唯一 bf16 的是 `muon_nsbf16` 效率对照臂）
- batch=16、accum=2、max_len=384、term_max=64、epochs=2、lr=2e-5、wd=0.01、warmup=0.1、clip=1.0
- 参数覆盖断言：`build_optimizers` 校验「优化器覆盖全部可训参数且无重复分组」，不满足直接抛错

## 5. 代码清单（14 个）

| 文件 | 作用 |
| --- | --- |
| `muon.py` | Newton-Schulz5 + Muon + HybridOptimizer + 参数分区（`rms` / `sqrt` / `unit` / `fro` 四种尺度） |
| `ridge.py` | 耦合 L2（`scope` / `reduce` 可选） |
| `train_exp4.py` | 统一训练器：`--opt adamw|muon|muon_ridge`，单次训练写 `metrics.json` |
| `run_exp4.py` | 波次编排（`w0/w1/w2/probe`），断点续跑，`ARMS` 表集中管理所有臂 |
| `equivalence.py` | δ 等价性：bootstrap CI + 三态判定 + 折×种子方差分解 |
| `report.py` | 报告生成器（9 章 + 附录 A/B + 3 张图） |
| `verify_muon.py` | T1–T6 工程校验（谱平坦度、尺度对齐、参数分区、MLP、累积等效、可复现） |
| `probe_compat.py` | T7：真实 BioBERT 复合反传（打分 CE + 边界头 + accum=2 + bf16） |
| `probe_crf_lora.py` | T8：BiLSTM-CRF 5×5 转移；T9：Q/V 挂 LoRA |
| `prepare_data.py` | 拼回 raw / stage2 资源并重建 5 折 |
| `paths.py` | 路径重定向（数据 / 输出） |
| `viz.py` | 无依赖 SVG 绘图，同时写 PNG 供 docx |
| `md_to_docx.py` | 报告 Markdown → docx（表格列宽自适应、图片嵌入） |
| `slim_runs.py` | 权重清理（默认预演，`--apply` 才删） |

## 6. 复现

```powershell
# 0) 环境（Python 3.9 + torch 2.5.1+cu124，实测 RTX 4060 Laptop 8GB）
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

# 1) 拼数据 + 重建 5 折
.venv\Scripts\python.exe code\prepare_data.py --src-root "<数据根目录>"

# 2) 工程验证（先 6/6 通过再训练）
.venv\Scripts\python.exe code\verify_muon.py --real-model 1

# 3) 训练：先单折，再全量（已完成自动跳过）
.venv\Scripts\python.exe -u code\run_exp4.py --stage w0
.venv\Scripts\python.exe -u code\run_exp4.py --stage w1 --seeds 13 7 23

# 4) 判定 + 报告（纯 CPU，读 runs/*/metrics.json）
.venv\Scripts\python.exe code\equivalence.py
.venv\Scripts\python.exe code\report.py
.venv\Scripts\python.exe code\md_to_docx.py --md report\exp4_report.md --out report\实验四_Muon适配_报告.docx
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

`runs/<tag>/` 只保留 `metrics.json` + `train_log.csv`；`best.pt` 与 `test_pred.jsonl` 未入包。

## 8. 已知限制

1. **候选召回封顶**：候选 cover 0.686 决定 strict recall 上限，0.686 以上优化器无能为力；
   以下仍可推动（实测 Muon 的 recall 随 lr 0.6281→0.6441→0.6522 单调上升）。
   要把「上限」与「当前值离上限还有距离」分开写。
2. **2 epoch**：1 epoch 后已开始过拟合，Muon 的收敛优势在这个预算下会被压缩。
3. **探测档只有单折单种子**：wd=0、warmup、Bfro 三组都只有 fold0/s13，只能作因果归因，
   不作统计判定。
4. **Ridge 只在头上**：encoder 作用域仍缺（需 mean 归一化，且会与 AdamW 的 decoupled wd 混淆归因）。

## 9. 数据保密

`runs/` 里的 surface / span / HPO ID 均由 PatientPheX 金标派生，
**不得上传公共仓库或对外分发**；代码与纯聚合数字可以。
