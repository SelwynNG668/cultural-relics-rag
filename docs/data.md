# 数据说明

## 来源与许可

- 馆藏文字：[國立故宮博物院（臺北）开放资料](https://digitalarchive.npm.gov.tw/opendata/)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 标注。
- 整理版：[NPM-Artifact-Explanation-Benchmark](https://huggingface.co/datasets/shunanhe/NPM-Artifact-Explanation-Benchmark) v0.1.1，He, Shunan 整理，DOI 10.57967/hf/10612，按 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 发布。

仅使用文字资料，图像未纳入。非商业使用需保留双重来源信息。

## 上游文件

将固定版本的上游 Parquet 保存为 `data/source/npm.parquet`：

<https://huggingface.co/datasets/shunanhe/NPM-Artifact-Explanation-Benchmark/resolve/4b37f187c64e3ac8d76b3b73936ef274bc6d9d4d/data/corpus-00000-of-00001.parquet>

SHA-256：`508ad5dd661d77a8ea57adf6012328ca7cb59cbb0979914ab3fd91090905bb48`。也可用 `scripts/make_seed.py` 生成最小铜器种子包，或将铜器标注包保存为 `data/source/copper-v1.zip`。

## 构建与标注

- 正式库共 1,000 件：铜器 400、陶瓷 250、玉器 250、珐琅 100；全库演示为 12 类、28,826 条记录。主库按固定种子筛选，记录保留藏品编号与来源，去重键为馆藏记录标识。
- 题目使用简体，馆藏原文保留繁体供引用，检索前做繁简归一。长说明按最多 320 字符、72 字符重叠切分，每个主库段落记录其全库 ID。
- 评估含 30 道开发题与 200 道测试题（170 可答 / 30 不可答），保留原 100 题并新增 100 题。无答案标签仅对应 1,000 条正式库，评分时才加载 `*.gold.jsonl`。
- 人工标注在 `annotations/hand-authored.tsv`，扩展题证据标注在 `annotations/test200-positives.tsv`、`annotations/test200-negatives.tsv`；`data/baseline/` 保存原 100 题标注。测试题和答案不得用于训练或提示示例。
