# 复现实验

正式评测版本 `evaluation/test200`：同一张 RTX 4090 D，K=8，比较直接问答、BM25、向量检索与混合检索。生成用 Qwen3-8B，评分用 Qwen2.5-7B-Instruct。提示在 `relic_rag/inference.py`，评分口径在 `relic_rag/evaluation.py`，模型版本在 `scripts/fetch_models.py`。

## 环境

```bash
mkdir -p .cache/tmp .cache/pip data/source
python3 -m venv .venv
source env.sh
python -m pip install --index-url https://download.pytorch.org/whl/cu126 'torch==2.8.0+cu126'
python -m pip install -r requirements-lock.txt
python -m pip check
python scripts/fetch_models.py embedding generator judge
```

生成中文 PDF 需 fontconfig 与 WenQuanYi Zen Hei（Debian/Ubuntu：`fontconfig`、`fonts-wqy-zenhei`）。模型下载支持断点续传，可用 `HF_ENDPOINT` 指定镜像，完成后离线加载。

## 运行

已有逐题输出时复算指标：

```bash
source env.sh
python scripts/apply_recorded_review.py
python -m relic_rag aggregate --split test
python -m scripts.summarize_test200
```

从语料重建并完整运行（先按 README 下载 `npm.parquet`）：

```bash
source env.sh
python scripts/make_seed.py
python -m relic_rag prepare
python -m relic_rag freeze
python -m relic_rag validate
python -m unittest discover -s tests
python -m relic_rag index --scope main
python -m relic_rag index --scope full
python -m relic_rag tune
python -m scripts.extend_test
python -m relic_rag validate
python -m relic_rag experiment --split dev --smoke 3
python -m relic_rag experiment --split test
python -m relic_rag judge --split test
python scripts/apply_recorded_review.py
python -m relic_rag aggregate --split test
python -m scripts.summarize_test200
python -m relic_rag report
```

## 参数与口径

- 只用开发集选 K：比较三种 RAG 的平均 Recall@K、平均 MRR@K，取较小 K；RRF 两路各取 50 个候选，常数为 60。
- 答案正确率以可答题为分母；正确拒答率以不可答题为分母；引用准确率按全部输出引用计；证据支持率按 RAG 作答计；检索指标只算可答题，支持等价证据组。
- 拒答分型见 `results/test200-breakdown.json`；部分可答题在关键部分缺证据时仍按原协议拒答。
- 本版关闭 Qwen3 默认参数覆盖与采样，重新生成并评估了 800 条回答；运行与判分支持断点续跑。
- 开发集诊断：`python -m scripts.dev_diagnostics`（加 `--prompts` 运行 90 次直接问答），结果写入 `runs/supplement-*.json`。
