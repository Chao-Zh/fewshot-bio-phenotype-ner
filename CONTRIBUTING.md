# 协作与提交规范

为保证仓库结构清晰、历史可读，请遵循以下约定。

## 1. 目录约定

```
medical_ner_preprocess/   阶段一：数据预处理核心包（Python 包，来回相对导入）
stage2/                   阶段二：候选生成 + 无学习基线（code/ 下放源码）
stage3/                   阶段三：候选重排 + 边界校正（code/ + docs/）
stage4/                   阶段四：优化器替换 + 等价性检验（code/ + report/）
```

- **阶段一核心模块必须放在 `medical_ner_preprocess/` 内**，因为模块间使用 `from .xxx import` 相对导入；放到根目录会直接破坏 `import`。
- 根目录只放：包目录、入口脚本（`run_pipeline.py` / `run_real_pipeline.py` / `build_200_dataset.py`）、`patientpheX_adapter.py`、文档与工程配置。

## 2. 禁止提交的数据

以下内容已被 `.gitignore` 屏蔽，**不要用 `git add -f` 强行提交**：

- 原始/派生数据：`*.jsonl`、`*.csv`、`*.obo`、`pdf_text.txt`
- 运行产物：`output/`、`output_lex/`、`stage2_delivery/`、`candidates_*.jsonl`、`submit_pred_*.jsonl`、`metrics.json` 等
- 模型权重、压缩包、大文件

> 数据受天池保密条款约束，泄露后果严重。提交前请先 `git status` 核对。

## 3. 分支与提交

- 新功能/实验从 `main` 拉分支：`feat/stage2-xxx`、`fix/stage3-yyy`、`docs/zzz`。
- 提交信息用英文祈使句，首行 <= 72 字符，**不要用 "Add files via upload" 这类网页上传的默认信息**。
  推荐格式：

  ```
  <type>(<scope>): <summary>

  <body 可选：为什么改、影响范围>
  ```

  常用 type：`feat` 新功能 / `fix` 修复 / `docs` 文档 / `refactor` 重构 / `chore` 杂项 / `test` 测试。
  scope 用阶段或模块名，如 `stage1`、`stage2`、`stage3`、`pkg`。

- 一个提交只做一件事；不要把整批文件覆盖式上传。
- 合并前先 `git pull --rebase`，保持线性历史。

## 4. 本地校验（提交前必做）

```bash
# 语法编译全部 Python
python -c "import compileall,sys; sys.exit(0 if compileall.compile_dir('.', quiet=1) else 1)"

# 阶段一包导入自检
python -c "import medical_ner_preprocess; print(medical_ner_preprocess.__version__)"

# 入口脚本自检
python run_pipeline.py --help
```

## 5. 目录搬迁说明

若确需调整目录（如新增阶段），请**单独一个提交**只做移动（`git mv`），并在提交信息里写明 `refactor: move ...`，便于 review 与回溯。
