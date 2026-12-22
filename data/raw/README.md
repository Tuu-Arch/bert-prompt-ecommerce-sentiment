# 数据来源与许可

本目录中的实验数据已经替换为来源可追溯、许可证明确的公开中文评论数据集，旧版来源不明的 `jd_reviews_10k.csv` 已从当前版本仓库中删除。

## 上游数据集

- **数据集仓库**：<https://github.com/tyqiangz/multilingual-sentiment-datasets>
- **固定提交**：`0f4d140251eda600db2be6ecd8f92dce454be2b7`
- **许可证**：Apache License 2.0（仓库根目录 `LICENSE`，本地副本见本目录 `LICENSE_APACHE-2.0.txt`）
- **中文子集目录**：`data/chinese/`，原始标签为 `negative / neutral / positive` 三分类，`source` 字段均为 `amazon_reviews_multi`
- **原始出处**：Amazon Reviews Multi（多语言亚马逊评论语料）；聚合仓库 README 声明其仅汇总各数据集，版权归原作者所有。引用时同时注明聚合仓库与原始来源更规范。
- **上游文件规模**：`train.csv` 120,000 行（三类各 40,000）、`valid.csv` 3,000 行（各 1,000）、`test.csv` 3,000 行（各 1,000）。

按原始 tag 获取方式（本机因网络不稳定采用 Git SSH 稀疏克隆校验）：

```powershell
git clone --depth 1 --filter=blob:none --sparse git@github.com:tyqiangz/multilingual-sentiment-datasets.git data/external/upstream
git -C data/external/upstream sparse-checkout set data/chinese
```

## 本文使用的 12k 分层抽样版本

`src/prepare_dataset.py` 以固定上游提交和 `seed=42` 生成 `amazon_zh_reviews_12k.csv`：

1. 标签映射：`negative→0`、`neutral→1`、`positive→2`；
2. 对 `html.unescape + 空白规范化 + strip` 后的文本做全局精确去重；跨 split 重复时按 `test > val > train` 只保留一处，避免泄漏；
3. 在每个原始 split 内按三分类标签分层随机抽样：train 每类 3,000、val 每类 500、test 每类 500，共 12,000 行。

输出字段：`id, text, label, label_name, split, source, upstream_row`。抽样统计保存在 `amazon_zh_reviews_12k.stats.json`。本文件 SHA-256：`FB5C37F7829F1ED4C8F704D8A34FD14D01534DC179302202E515A3DB638FD137`。

后续 `src/preprocess.py` 会删除中性样本（label=1），并把正面 `2→1`、负面 `0→0`，得到二分类训练集 6,000（正负各 3,000）、验证集 1,000（各 500）、测试集 1,000（各 500），合计 8,000 条。

`data/external/`（完整上游文件）以及 `data/processed*/`、`outputs/` 已被 `.gitignore` 忽略，不提交到 Git。
