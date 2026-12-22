# 基于 BERT Prompt 微调的电商评论情感极性分析

> **阶段：本科毕业设计 · 使用 Apache-2.0 公开中文评论数据重跑 E1/E2 已完成**
> 旧版来源不明的 `jd_reviews_10k.csv` 及其全部结果已删除；当前数据为有明确来源、许可证和固定提交的可追溯版本。E1（BERT 全量微调）与 E2（人工模板 + 标签词映射的 Hard Prompt 微调）均在新数据上重新训练。

## 1. 课题概况

- **研究对象**：中文电商评论
- **任务**：评论级情感极性二分类（正面 / 负面）
- **研究目标**：在统一数据划分和评价口径下，比较中文 BERT 全量微调与 Hard Prompt 微调的效果、错误分布和训练开销。

## 2. 数据来源与许可

- 上游仓库：[tyqiangz/multilingual-sentiment-datasets](https://github.com/tyqiangz/multilingual-sentiment-datasets)
- 许可证：**Apache-2.0**（本地副本 `data/raw/LICENSE_APACHE-2.0.txt`）
- 固定 commit：`0f4d140251eda600db2be6ecd8f92dce454be2b7`
- 中文子集来源字段均为 `amazon_reviews_multi`；原始上游数据 train 120,000 / valid 3,000 / test 3,000，三分类各 1/3
- 通过 `src/prepare_dataset.py`（seed=42）对 `html.unescape` + 空白规范化后的文本做**全局精确去重**（跨 split 重复按 test > val > train 保留一次），再在每个官方 split 内分层抽样，得到 `data/raw/amazon_zh_reviews_12k.csv`：12,000 条，负面/中性/正面各 4,000（train 9,000、val 1,500、test 1,500）
- `src/preprocess.py` 删除中性样本，把正面 `2→1`、负面 `0→0`，得到实验用二分类数据：**train 6,000（正负各 3,000）、val 1,000（各 500）、test 1,000（各 500）**
- 详细来源、抽样规则与哈希见 `data/raw/README.md` 与 `docs/experiments.md`

## 3. 当前进度

- [x] 完成公开许可数据获取、许可证与 commit 核验
- [x] 完成 `src/prepare_dataset.py`（去重、防泄漏分层抽样）和 `src/preprocess.py`
- [x] E1/E2 冒烟测试在新数据上通过
- [x] 完整 E1：BERT 全量微调（新数据）
- [x] 完整 E2：Hard Prompt 微调（新数据）
- [x] 更新论文摘要、第 3 章、第 5 章、第 6 章、实验记录与结果图表
- [ ] 参考文献格式核对、按学校模板排版、多种子/逐样本误差分析（可选后续）

## 4. 目录说明

```text
.
├── README.md
├── requirements.txt
├── configs/
│   ├── baseline.yaml            # E1 BERT 全量微调
│   └── prompt.yaml              # E2 Hard Prompt 微调
├── data/
│   ├── raw/
│   │   ├── amazon_zh_reviews_12k.csv        # 12k 三分类分层抽样数据（已提交）
│   │   ├── amazon_zh_reviews_12k.stats.json # 抽样与去重统计
│   │   ├── LICENSE_APACHE-2.0.txt
│   │   └── README.md                        # 来源、许可、抽样方法
│   ├── external/                # 上游完整文件，本地忽略
│   ├── processed/               # 二分类数据，本地忽略
│   └── processed_smoke/         # 冒烟测试抽样，本地忽略
├── docs/
│   ├── proposal-outline.md
│   ├── thesis-draft.md
│   ├── experiments.md
│   └── figures/                 # 由真实 result.json 生成的论文图
├── outputs/                     # 模型输出，本地忽略
├── src/
│   ├── prepare_dataset.py       # 上游数据去重与分层抽样
│   ├── preprocess.py            # 清洗、去中性、标签映射
│   ├── dataset.py
│   ├── train.py                 # E1
│   ├── prompt_train.py          # E2
│   └── plot_results.py          # 生成第 5 章图表
├── .gitignore
└── .gitattributes
```

## 5. 运行步骤（PowerShell，在仓库根目录）

```powershell
# 0) 安装依赖
pip install -r requirements.txt

# 1) 若要从上游重建抽样数据（完整上游文件放在 data/external/chinese）
python src/prepare_dataset.py --upstream-dir data/external/chinese --seed 42

# 2) 数据预处理
python src/preprocess.py
# 可选：生成每 split 100 条的冒烟数据
python src/preprocess.py --output-dir data/processed_smoke --max-per-split 100 --seed 42

# 3) 训练（首次加载模型若网络受限，设置镜像或离线）
$env:HF_ENDPOINT = "https://hf-mirror.com"
python src/train.py --config configs/baseline.yaml --data-dir data/processed --output-dir outputs/e1 --seed 42
python src/prompt_train.py --config configs/prompt.yaml --data-dir data/processed --output-dir outputs/e2 --seed 42

# 4) 由 outputs/e1/result.json 和 outputs/e2/result.json 生成论文图
python src/plot_results.py
```

默认配置：`bert-base-chinese`，`max_length=128`，`batch_size=16`，最多 5 epoch，`learning_rate=2e-5`，`weight_decay=0.01`，`warmup_ratio=0.1`，`seed=42`，`patience=2`，CPU 训练。每个 epoch 在验证集计算 Macro-F1，保存最优 checkpoint；训练后重新加载最优模型，只在测试集上评估一次。

## 6. 新数据上的正式结果

测试集 1,000 条（正负各 500），Precision / Recall 以正面类为正例：

| 模型 | Accuracy | Precision（正面） | Recall（正面） | Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| E1 BERT 全量微调 | 0.9460 | 0.9646 | 0.9260 | 0.9460 |
| E2 Hard Prompt 微调 | 0.9480 | 0.9516 | 0.9440 | 0.9480 |

- E1 最优 epoch=2（验证 Macro-F1=0.9380），约 4 个 epoch 后早停，训练计时累计 10898.73 秒（约 181.6 分钟）
- E2 最优 epoch=2（验证 Macro-F1=0.9450），约 4 个 epoch 后早停，训练计时累计 12558.52 秒（约 209.3 分钟）
- 混淆矩阵、逐轮曲线、对比分析与局限性见 `docs/thesis-draft.md` 第 5 章和 `docs/experiments.md`
- 结论：E2 测试集 Accuracy 94.80%、Macro-F1 94.80%，略高于 E1 的 94.60% / 94.60%；E2 正面类 Recall 高 1.80 个百分点，但 Precision 低 1.30 个百分点，训练计时多 15.2%，且仍为全参微调。差异较小、仅单次随机种子运行，不足以宣称稳定优越。

完整上游原始文件（`data/external/`）、模型权重与 `outputs/` 均仅本地保存；已提交的 12k 抽样输入、数据来源、许可与抽样方法均可追溯，详细实验记录见 [docs/experiments.md](docs/experiments.md)。
