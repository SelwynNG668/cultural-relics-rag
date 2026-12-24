# 文物知识问答系统（任务 6）

基于台北故宫开放馆藏文字，对比直接问答、BM25、向量检索与混合检索。正式评测覆盖 1,000 件文物、2,019 个证据段落、200 道测试题（170 可答 / 30 不可答）和 800 条回答；Web 原型可切换到 28,826 条记录的全库。

## 结果

生成模型为 Qwen3-8B，评分模型为 Qwen2.5-7B-Instruct，K=8，在同一张 RTX 4090 D 上评测。

| 方法 | 可答题答对 | 正确拒答 | Recall@8 | 引用准确率 | 证据支持率 |
|---|---|---|---|---|---|
| 直接问答 | 4/170（2.4%） | 29/30（96.7%） | — | — | — |
| BM25 | 165/170（97.1%） | 26/30（86.7%） | 99.1% | 183/204（89.7%） | 166/172（96.5%） |
| 向量检索 | 162/170（95.3%） | 26/30（86.7%） | 98.5% | 180/197（91.4%） | 166/169（98.2%） |
| 混合检索 | 168/170（98.8%） | 27/30（90.0%） | 99.7% | 186/200（93.0%） | 169/172（98.3%） |

完整指标与拒答分型见 [results/test-summary.json](results/test-summary.json)、[results/test200-breakdown.json](results/test200-breakdown.json)；人工核验见 [docs/human-review.md](docs/human-review.md)。

## 快速开始

Linux x86-64、Python 3.10、CUDA 12.6、支持 BF16 的 GPU。完整复现命令见 [docs/reproduction.md](docs/reproduction.md)。

```bash
mkdir -p .cache/tmp .cache/pip data/source artifacts
python3 -m venv .venv && source env.sh
python -m pip install --index-url https://download.pytorch.org/whl/cu126 'torch==2.8.0+cu126'
python -m pip install -r requirements-lock.txt
python scripts/fetch_models.py embedding generator judge

curl -fL 'https://huggingface.co/datasets/shunanhe/NPM-Artifact-Explanation-Benchmark/resolve/4b37f187c64e3ac8d76b3b73936ef274bc6d9d4d/data/corpus-00000-of-00001.parquet' -o data/source/npm.parquet
echo '508ad5dd661d77a8ea57adf6012328ca7cb59cbb0979914ab3fd91090905bb48  data/source/npm.parquet' | sha256sum -c -
python scripts/make_seed.py
python -m relic_rag prepare
python -m relic_rag freeze
python -m scripts.extend_test
python -m relic_rag validate
python -m relic_rag index --scope main
python -m relic_rag index --scope full
python -m relic_rag serve --port 7860
```

## 数据与许可

馆藏文字来自[國立故宮博物院（臺北）](https://digitalarchive.npm.gov.tw/opendata/)，按 CC BY 4.0 标注；整理版 [NPM-Artifact-Explanation-Benchmark](https://huggingface.co/datasets/shunanhe/NPM-Artifact-Explanation-Benchmark) v0.1.1（He, Shunan，DOI 10.57967/hf/10612）按 CC BY-NC 4.0 发布。仅使用文字资料，非商业使用需保留双重来源信息，详见 [docs/data.md](docs/data.md)。
