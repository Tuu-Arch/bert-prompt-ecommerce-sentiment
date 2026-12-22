# 实验记录（Apache-2.0 中文评论数据集 × E1/E2 重跑）

> 本文件记录 2026-12-22 至 2026-12-23 在新数据上的完整实验。旧版来源不明的 `jd_reviews_10k.csv` 及全部旧结果、旧图表已从当前仓库版本删除，本文不再记录或引用旧数字。

## 1. 数据集来源与许可

- 仓库：<https://github.com/tyqiangz/multilingual-sentiment-datasets>
- 固定 commit：`0f4d140251eda600db2be6ecd8f92dce454be2b7`
- 许可证：**Apache-2.0**，本地副本 `data/raw/LICENSE_APACHE-2.0.txt`
- 上游目录：`data/chinese/`（`train.csv` 120,000 条、`valid.csv` 3,000 条、`test.csv` 3,000 条），三个官方 split 内 negative / neutral / positive 各占 1/3
- `source` 字段均为 `amazon_reviews_multi`；原始语料为 Keung 等，2020 的 Multilingual Amazon Reviews Corpus
- 本地完整上游文件在 `data/external/chinese/`，已被 `.gitignore` 忽略；经过 `git clone --depth 1 --filter=blob:none --sparse` + `sparse-checkout` 取回并核验头提交
- 来源、抽样与哈希说明见 `data/raw/README.md`

## 2. 抽样与去重（prepare_dataset.py）

`src/prepare_dataset.py --seed 42`：

1. 映射 `negative→0, neutral→1, positive→2`；
2. 对 `html.unescape` + 连续空白合并 + strip 后的文本全局精确去重；跨 split 重复按 `test > val > train` 保留，避免泄漏。原始 126,000 条去除 2,701 条重复，剩余 123,299 条（train 117,319、val 2,982、test 2,998）；
3. 每个官方 split 内按三分类标签分层随机抽样：train 每类 3,000（9,000 条）、val 每类 500（1,500 条）、test 每类 500（1,500 条）；
4. 输出 `data/raw/amazon_zh_reviews_12k.csv`（12,000 条，三类各 4,000；负/中/正；seed=42），字段 `id,text,label,label_name,split,source,upstream_row`；统计见 `amazon_zh_reviews_12k.stats.json`，文件 SHA-256 `FB5C37F7829F1ED4C8F704D8A34FD14D01534DC179302202E515A3DB638FD137`。

12k 输入数据质量：缺失值 0、空文本 0、原始精确重复 0、首尾空白 0；字符长度 最小 13 / 均值 50.29 / 中位数 37 / 最大 833；含 HTML 标签样式片段 2 条、URL 1 条、数字 2,160 条、拉丁字母 1,105 条；HTML 实体 0 条。

## 3. 预处理与实验数据

`python src/preprocess.py`：`utf-8` 读取；`html.unescape`；连续空白合并为单空格并 strip；删除 `label == 1` 中性样本；`2→1`（正面）、`0→0`（负面）；沿用 `split`。

| 划分 | 负面 | 正面 | 合计 | 平均字符数 | 中位字符数 | 最短 / 最长字符数 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| train | 3,000 | 3,000 | 6,000 | 51.09 | 37 | 13 / 799 |
| val | 500 | 500 | 1,000 | 48.28 | 36 | 17 / 347 |
| test | 500 | 500 | 1,000 | 49.90 | 35 | 18 / 715 |
| 合计 | 4,000 | 4,000 | 8,000 | — | — | — |

清洗后各 split 空文本 0、精确重复 0、两两交集 0（无跨划分泄漏）。`bert-base-chinese` token 统计（不含特殊标记）：train 均值 50.02 / 中位 36 / 最大 788；val 47.24 / 36 / 343；test 48.67 / 34 / 668。E1 正文预算 126 token，清洗后 train/val/test 超过 126 token 的条数为 296/36/41；E2 模板占 21 token、正文预算 107，超过 107 的条数为 419/61/67。这是重要的公平性限制。

## 4. 运行环境与命令

Windows；Python 3.14.5；PyTorch 2.12.0+cpu；Transformers 5.27.1；pandas 3.0.3；NumPy 2.4.6；scikit-learn 1.9.0；matplotlib 已安装并加入 requirements；CUDA 不可用。模型缓存为 `bert-base-chinese`；训练时设置 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`。

```powershell
python src/preprocess.py
python src/preprocess.py --output-dir data/processed_smoke --max-per-split 100 --seed 42
python src/train.py --config configs/baseline.yaml --data-dir data/processed --output-dir outputs/e1 --seed 42
python src/prompt_train.py --config configs/prompt.yaml --data-dir data/processed --output-dir outputs/e2 --seed 42
python src/plot_results.py
```

超参数：E1/E2 共用 `bert-base-chinese`、`max_length=128`、`batch_size=16`、最大 5 epoch、学习率 2e-5、weight decay 0.01、warmup ratio 0.1、seed=42、patience=2、AdamW；E1 为 `AutoModelForSequenceClassification`，E2 为 `AutoModelForMaskedLM`，模板 `评论：{text}。总的来说，这条评论让人感到[MASK]。`，标签词 `负面→差/烂/坏`（2345/4162/1776）、`正面→好/棒/赞`（1962/3472/6614），均单 token；训练目标为正确类别首个标签词的交叉熵，预测时各类标签词概率求和取大。

## 5. 新数据冒烟测试（不作为正式结果）

每 split 100 条（正负各 50），1 epoch：

| 模型 | 验证 Accuracy | 验证 Macro-F1 | 测试 Accuracy | 测试 Macro-F1 | 训练计时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| E1 | 0.7700 | 0.7700 | 0.7600 | 0.7599 | 37.69 s |
| E2 | 0.9000 | 0.8996 | 0.8400 | 0.8368 | 43.78 s |

仅确认新数据、标签映射与两条训练代码可运行；正式结论只使用下面的 E1/E2 完整结果。

## 6. E1 BERT 全量微调（正式）

来源：`outputs/e1/result.json`；测试集 1,000 条（正负各 500），Precision/Recall 以正面类为正例；最优 epoch=2，`best_val_macro_f1=0.9379878456177411`；共训练 4 epoch 后早停，`total_train_time_sec=10898.7301307`（181.6 分钟，不含验证与保存）。

| epoch | train_loss | train_time_sec | val Accuracy | val Macro-F1 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.2758833316 | 2334.37144 | 0.9300 | 0.9299955197 |
| 2（最优） | 0.1185821374 | 2981.04761 | 0.9380 | 0.9379878456 |
| 3 | 0.0613689784 | 2973.53550 | 0.9380 | 0.9379841239 |
| 4 | 0.0393030521 | 2609.77559 | 0.9380 | 0.9379699775 |

测试集：Accuracy=0.9460，Precision(正面)=0.9645833333，Recall(正面)=0.9260，Macro-F1=0.9459783914；混淆矩阵（行真实 [负面,正面]，列预测 [负面,正面]）`[[483,17],[37,463]]`；正确 946/1000，错误 54（负面→正面 17，负面类行内 3.4%；正面→负面 37，正面类行内 7.4%）。

## 7. E2 Hard Prompt 微调（正式）

来源：`outputs/e2/result.json`；同数据划分、同基座、seed=42；`best_epoch=2`，`best_val_macro_f1=0.9449986249656241`；共 4 epoch 后早停，`total_train_time_sec=12558.5229015`（209.3 分钟）。

| epoch | train_loss | train_time_sec | val Accuracy | val Macro-F1 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.3684448274 | 2931.04913 | 0.9280 | 0.9279065669 |
| 2（最优） | 0.1306847133 | 3140.23908 | 0.9450 | 0.9449986250 |
| 3 | 0.0735465455 | 3553.02337 | 0.9410 | 0.9409985250 |
| 4 | 0.0379054995 | 2934.21133 | 0.9400 | 0.9399978399 |

测试集：Accuracy=0.9480，Precision(正面)=0.9516129032，Recall(正面)=0.9440，Macro-F1=0.9479991680；混淆矩阵 `[[476,24],[28,472]]`；正确 948/1000，错误 52（负面→正面 24，负面类行内 4.8%；正面→负面 28，正面类行内 5.6%）。

## 8. 对比与结论

| 模型 | Accuracy | Precision(正面) | Recall(正面) | Macro-F1 | 正确/错误 | 训练计时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E1 | 0.9460 | 0.9646 | 0.9260 | 0.9460 | 946 / 54 | 10898.73 s |
| E2 | 0.9480 | 0.9516 | 0.9440 | 0.9480 | 948 / 52 | 12558.52 s |

- E2−E1：Accuracy +0.0020（+0.20 pp，1,000 条中多正确 2 条）；Macro-F1 +0.0020208（+0.202 pp）；Precision −0.0129704（−1.297 pp）；Recall +0.0180（+1.80 pp）。
- 验证集最优 Macro-F1：E1 0.9380、E2 0.9450（E2 高约 0.70 pp），但这是否显著未检验。
- 错误分布更均衡：E1 两类误判 17/37，E2 为 24/28；E2 多识别出 9 条正面（472 对 463），但负面被判为正面多 7 条（24 对 17）。
- E2 训练计时多 1659.79 s，相对多 15.2%。两种方案均更新 BERT 全部参数（可训练参数占比 100%），Hard Prompt 在本文并非参数高效微调；MLM 词表级输出头、模板额外 token、CPU 负载波动都可能影响计时，不能把差异唯一归因。
- 公平性限制：E2 模板占 21 token，正文预算 107（E1 为 126）；清洗后 E1/E2 截断条数 train 296/419、val 36/61、test 41/67；E1/E2 任务头不同；仅 seed=42 单次运行、单一固定模板/标签词，无多种子、无显著性检验、无消融；没有导出逐样本预测与置信度，5.5 节只有聚合误差分析。结论应表述为“本设置单次运行中 E2 略优”，不宜泛化为稳定优越。

## 9. 图表生成与产物

`python src/plot_results.py` 读取两份真实结果，不重新训练；输出到 `docs/figures/`：

- `fig5-1_training_curves.png`：训练损失与验证 Macro-F1 曲线（星标最优 epoch；纵轴自动适配新结果）
- `fig5-2_test_metrics.png`：测试集四项指标对比（纵轴 0.80–1.00，图中注明放大）
- `fig5-3_confusion_matrices.png`：E1/E2 测试集混淆矩阵（样本数及行内占比，标题 1000 条）
- `fig5-4_training_time.png`：E1/E2 训练计时对比（E2 多 15.2%）

所有图为 2026-12-23 由新 `result.json` 重新生成并人工检查无标签重叠/中文乱码；论文第 5 章已引用图 5-1 至 5-4。
