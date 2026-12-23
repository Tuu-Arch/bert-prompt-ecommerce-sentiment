# 基于 BERT Prompt 微调的电商评论情感极性分析

> **文档状态：论文初稿（全文正文、数据来源、E1/E2 结果与结论均已完成；按学校模板排版前请核对封面、页眉页脚和参考文献格式）**
>
> 本文件是毕业论文的 Markdown 初稿，Word 版本由同一内容生成，二者正文口径一致。
>
> 当前数据为 `tyqiangz/multilingual-sentiment-datasets` 的 Apache-2.0 中文 Amazon 评论抽样版本（固定 commit，seed=42）；已删除旧版来源不明的 `jd_reviews_10k.csv` 与其旧结果。新 E1/E2 的结果分别来自 `outputs/e1/result.json` 与 `outputs/e2/result.json`。

---

## 摘要

随着电商平台评论数量的快速增长，自动识别评论的情感倾向对消费者决策和商家运营具有实际价值。本文以中文电商评论为研究对象，将任务设定为评论级情感极性二分类。实验数据来自公开 GitHub 仓库 `tyqiangz/multilingual-sentiment-datasets` 的中文子集（Apache-2.0 许可，固定提交版本），其原始来源字段为 `amazon_reviews_multi`。上游语料共 126,000 条，经全局精确去重、跨划分防泄漏处理和按标签分层抽样，得到 12,000 条三分类数据；预处理阶段再剔除中性样本，将正面/负面映射为 1/0，最终得到训练集 6,000、验证集 1,000、测试集 1,000，共 8,000 条正负完全均衡的评论。

以 `bert-base-chinese` 为共享基座，本文比较了两种方法：一是基于序列分类头的 BERT 全量微调基线（E1），二是人工模板加标签词映射的 Hard Prompt 微调（E2）。E2 在评论后加入包含 `[MASK]` 的模板，使用掩码语言模型头预测标签词，并按标签词集合概率判断情感极性。两种方法均在 CPU 上训练，使用相同的数据划分、随机种子 42 与评价口径，按验证集 Macro-F1 选择最优 checkpoint，测试集仅评估一次。

实验结果表明，E1 与 E2 均在第 2 个 epoch 取得最佳验证集 Macro-F1（分别为 0.9380 和 0.9450），并在第 4 个 epoch 后早停。在 1,000 条测试样本上，E1 的 Accuracy 为 94.60%、Macro-F1 为 94.60%、正面类 Precision 为 96.46%、Recall 为 92.60%；E2 的 Accuracy 为 94.80%、Macro-F1 为 94.80%、正面类 Precision 为 95.16%、Recall 为 94.40%。与全量微调相比，Hard Prompt 微调的 Accuracy 和 Macro-F1 分别高约 0.20 和 0.20 个百分点，正面类 Recall 高 1.80 个百分点，但 Precision 低约 1.30 个百分点，两类误判数量更均衡（17/37 对 24/28）。E2 仍更新全部参数，训练计时累计约多 15.2%。上述差异仅来自单次运行、单一模板和 1,000 条测试样本，不能据此宣称显著优越；Hard Prompt 的数值结果仅略高于 E1，差异很小且不足以证明稳定优越，选择时需综合考虑精确率、召回率与训练开销。

**关键词**：情感分析；中文电商评论；BERT；Prompt 微调；标签词映射

## Abstract

With the rapid growth of online reviews on e-commerce platforms, automatically identifying the sentiment tendency of reviews has practical value for consumer decision-making and merchant operations. This thesis studies review-level binary sentiment polarity classification for Chinese e-commerce reviews. The experimental data come from the Chinese subset of the public GitHub repository `tyqiangz/multilingual-sentiment-datasets` under the Apache-2.0 license at a fixed commit; its `source` field is `amazon_reviews_multi`. From the 126,000 upstream reviews, global exact deduplication, leakage-safe cross-split handling and stratified sampling produce a 12,000-review, three-class dataset. Preprocessing then removes neutral samples and maps positive/negative labels to 1/0, yielding 6,000 training, 1,000 validation and 1,000 test reviews—8,000 reviews in total with perfectly balanced binary classes.

Using `bert-base-chinese` as the shared backbone, this thesis compares full fine-tuning with a sequence classification head (E1) against Hard Prompt fine-tuning with a manually designed template and verbalizer mapping (E2). E2 appends a template containing `[MASK]`, uses the masked language modeling head to predict label words, and classifies polarity by the summed probabilities of each label-word set. Both methods are trained on CPU with identical data splits, random seed 42 and evaluation protocol. The checkpoint with the best validation Macro-F1 is selected, and the test set is evaluated only once.

Both E1 and E2 achieve their best validation Macro-F1 at epoch 2 (0.9380 and 0.9450, respectively) and stop early after epoch 4. On the 1,000 test reviews, E1 achieves an Accuracy of 94.60%, a Macro-F1 of 94.60%, a positive-class Precision of 96.46% and a Recall of 92.60%; E2 achieves 94.80%, 94.80%, 95.16% and 94.40%, respectively. Relative to full fine-tuning, Hard Prompt fine-tuning improves Accuracy and Macro-F1 by about 0.20 percentage points and positive-class Recall by 1.80 percentage points, but lowers Precision by about 1.30 percentage points. Its two error counts are more balanced (17/37 versus 24/28). E2 still updates all parameters and its recorded training time is about 15.2% higher. These differences come from a single run, a single template and only 1,000 test samples, so they do not establish statistical superiority. The numerical results of Hard Prompt are only slightly higher than those of E1, and the difference is too small to demonstrate stable superiority; the choice should therefore balance precision, recall and training cost.

**Keywords**: sentiment analysis; Chinese e-commerce reviews; BERT; prompt tuning; verbalizer mapping

---

## 第 1 章 绪论

### 1.1 研究背景

随着电商平台的发展，商品评论数量快速增长。消费者在购买前会参考其他用户对商品的评价，商家也需要从大量评论中了解用户满意度。人工逐条阅读评论成本较高，因此使用自然语言处理技术自动判断评论的情感倾向具有实际应用价值。

预训练语言模型（如 BERT）通过大规模语料预训练获得通用语言表示，再通过下游任务微调适应具体任务。传统全量微调需要更新模型的大部分参数，在标注样本较少或算力有限时成本较高。Prompt 微调将任务重新表述为更接近预训练目标的形式，或在输入端引入可学习的连续提示，使模型以较少的可训练参数适应下游任务。

### 1.2 研究意义

1. **应用意义**：为电商评论的情感倾向分析提供一种可复现的方法和实验结果。
2. **方法意义**：比较 Prompt 微调与全量微调在小规模中文情感分类任务上的准确率和参数效率。
3. **学习意义**：完成从数据、模型、实验到论文写作的完整毕业设计训练。

### 1.3 国内外研究现状

互联网商品评论情感分析长期受到关注。张紫琼等<sup><a href="#ref-1">[1]</a></sup>对互联网商品评论情感分析的研究进行了综述；王婷和杨文忠<sup><a href="#ref-2">[2]</a></sup>从文本情感分析方法的角度梳理了相关研究进展；Zhou<sup><a href="#ref-3">[3]</a></sup>围绕在线消费者评论开展了情感分析与机器学习分类研究；陈伍香等<sup><a href="#ref-4">[4]</a></sup>将多头注意力 LSTM 用于游客评论文本的情感识别。这些工作说明，评论情感分析已经从传统特征与分类器逐步拓展到注意力机制和深度学习模型，并广泛应用于不同类型的评论文本。

随着预训练语言模型的发展，BERT 等模型成为文本情感分析的重要基础。顾梅花等<sup><a href="#ref-5">[5]</a></sup>提出 BERT 多层语义门控融合方法，用于古诗词问句意图识别，体现了 BERT 在中文特定领域文本理解中的迁移能力；刘明等<sup><a href="#ref-6">[6]</a></sup>从轻量级 BERT 到对话式 ChatGPT 讨论了大语言模型的教育应用原理、现状与挑战；Bai 等<sup><a href="#ref-7">[7]</a></sup>提出 MD-GCN，将注意力与多视图依赖图卷积网络结合用于方面级情感分析。相关研究为利用预训练语言模型解决文本分类与细粒度情感问题提供了方法参考。

情感分析的应用场景也在不断扩展。姜富伟等<sup><a href="#ref-8">[8]</a></sup>研究了大语言模型、文本情绪与金融市场；刘舰等<sup><a href="#ref-16">[16]</a></sup>构建 BERT-VADER-LDA 闭环决策模型，研究新能源汽车用户群体的情感协同演化；党然等<sup><a href="#ref-17">[17]</a></sup>利用决策者历史评论开展代理意见群体共识酒店推荐；吕晓亚和刘芳<sup><a href="#ref-18">[18]</a></sup>研究了基于直觉模糊集的中文教学评价文本挖掘方法；吴江等<sup><a href="#ref-19">[19]</a></sup>基于 IPA 模型分析乡村旅游景区游客满意度；诸竹君等<sup><a href="#ref-20">[20]</a></sup>利用 BERT 语言模型研究服务型制造技术创新与企业劳动要素市场势力。上述研究表明，评论情感与文本挖掘方法已服务于金融、汽车、酒店推荐、教育评价、旅游和服务制造等多个领域。

在多模态情感分析方面，赵京胜等<sup><a href="#ref-9">[9]</a></sup>研究基于双重解耦表征学习的多模态情感分析；李根等<sup><a href="#ref-10">[10]</a></sup>提出文本主导与多任务协同的多模态情感分析方法；彭森炀等<sup><a href="#ref-11">[11]</a></sup>关注模态不确定性与跨模态冲突感知；杨力等<sup><a href="#ref-12">[12]</a></sup>提出面向多模态情感分析的文本语义引导多层次特征融合网络；刘远远等<sup><a href="#ref-13">[13]</a></sup>综述了复杂场景下的多模态情感分析算法；Cheikhi 与 Nfaoui<sup><a href="#ref-14">[14]</a></sup>提出面向阿拉伯语多模态情感分析的门控多模态 Transformer（GMT）；李浩君等<sup><a href="#ref-15">[15]</a></sup>研究语义引导下多层特征融合的在线学习弹幕情感识别。这些研究表明，文本情感分析正与多种模态、多任务和复杂场景结合，但单模态中文评论的预训练模型适配仍然需要针对具体任务进行实验比较。

综上，已有研究为中文情感分析、预训练语言模型和深度学习方法提供了丰富基础，但仍有一些面向本课题的问题值得在统一口径下验证：在相同中文评论数据和基座上，Hard Prompt 微调与 BERT 全量微调的数值效果、错误分布和训练开销如何？其差异是否足以支持稳定结论？本文不提出新的情感分析模型，而是以许可明确、来源可追溯的公开中文评论数据和固定实验设置，对上述问题进行可复现的实证比较。

### 1.4 研究内容与目标

**研究内容**

1. **数据准备**：对公开中文电商评论数据进行清洗和标签映射，沿用原始 `split` 划分。
2. **基线模型**：基于 `bert-base-chinese` 实现全量微调基线。
3. **Prompt 微调**：实现人工模板 + 标签词映射的 Hard Prompt 微调。
4. **对比与评价**：在同一数据划分、同一基座模型下比较基线与 Prompt 微调，分析结果差异。

**研究目标**

- 完成一套可复现的数据处理和实验代码。
- 在测试集上报告 Accuracy、Precision、Recall、Macro-F1。
- 比较可训练参数比例、训练时间或显存占用等效率指标。
- 撰写符合学校要求的毕业论文并完成答辩。

### 1.5 论文组织结构

本文共分 6 章：第 1 章为绪论；第 2 章介绍相关理论与技术；第 3 章介绍数据集与预处理；第 4 章介绍模型与实验设计；第 5 章给出实验结果与分析；第 6 章总结全文并展望后续工作。

---

## 第 2 章 相关理论与技术

### 2.1 Transformer 与 BERT

Transformer 由编码器和解码器组成，其中编码器由多层相同的模块堆叠而成。每层主要包括多头自注意力（Multi-Head Self-Attention）和前馈神经网络，并配合残差连接与层归一化。自注意力通过查询、键、值向量计算序列中任意两个位置的相关性，使模型能够直接建模长距离依赖；多头机制则允许模型在不同表示子空间中同时关注不同的位置关系。由于自注意力本身不包含顺序信息，模型还需要加入位置编码。

BERT 只使用 Transformer 的编码器部分，并在大规模无标注语料上进行预训练。其核心预训练目标之一是掩码语言模型：随机选取输入序列中约 15% 的 token，其中大部分替换为 `[MASK]`，模型根据左右双向上下文预测被掩码位置原来的 token。BERT 还可使用下一句预测（Next Sentence Prediction，NSP）辅助预训练。经过预训练后，输入序列最前面的 `[CLS]` 位置输出汇总了序列级表示，在情感分类中通常将其接入线性分类层。

在下游微调阶段，分类头通常由 Dropout 和线性层组成，输出维度等于类别数，使用交叉熵损失端到端训练。本文 E1 使用 Hugging Face Transformers 的 `AutoModelForSequenceClassification`，加载 `bert-base-chinese` 后以 `[CLS]` 的池化表示接二分类头，并更新包括词嵌入、各层注意力和前馈网络在内的全部参数。

### 2.2 中文预训练模型

中文没有天然的空格分词，早期 BERT 模型通常采用字级或 WordPiece 子词方式处理中文文本。Google 发布的 `bert-base-chinese` 是在中文维基百科等中文语料上训练的 BERT-base 模型，通常为 12 层 Transformer 编码器、隐藏维度 768、12 个注意力头、约 1.1 亿参数，词表覆盖大量汉字与子词。`bert-base-chinese` 被 Hugging Face、PaddleNLP 等生态广泛支持，便于复现实验，因此本文将其作为 E1 与 E2 的共享基座。

全词掩码（Whole Word Masking，WWM）是中文预训练的一种重要策略。中文文本按 WordPiece 处理后，一个完整词语可能被拆成多个子词；若按子词为单位随机掩码，同一个词可能仅部分字符被遮蔽，模型可借助剩余字符较容易地还原，降低预训练难度。全词掩码以完整词语为单位确定掩码位置，将同一词的所有子词一并掩码，从而促使模型学习更高层的词语和语义表示。需要注意，预训练掩码策略是模型发布时的属性，本文使用公开的 `bert-base-chinese` 权重，不重新进行预训练，也不对其进行结构修改；WWM 主要作为理解中文 BERT 预训练背景的相关知识介绍。中文预训练模型已被用于古诗词问句意图识别等中文文本理解任务<sup><a href="#ref-5">[5]</a></sup>，而本文将其迁移到评论级情感极性分类。

### 2.3 Prompt 微调

Prompt 学习的基本思想是把下游任务改写成更接近语言模型预训练目标的形式。对于文本分类，可在原文中插入模板，把输入变成包含 `[MASK]` 的句子，再通过语言模型头在掩码位置上的概率分布判断类别。这种方法将“学习一个从文本表示到类别的分类器”部分转化为“选择什么样的提示和标签词”的问题。

常见 Prompt 方法可分为两条路线：

- **离散模板 + 标签词映射（Hard Prompt）**：在输入中插入人工设计的模板，将分类标签映射到标签词，通过标签词的概率完成预测。
- **连续提示（Soft Prompt）**：Prompt Tuning、Prefix-Tuning、P-Tuning / P-Tuning v2 等，在输入端或各层引入可学习的连续向量。

本文最终采用的主要 Prompt 微调方法是**离散模板 + 标签词映射（Hard Prompt）**；连续提示方法作为相关研究在文献综述中介绍，不纳入本轮实验。

具体地，设输入评论为 \(x\)，模板变换后得到序列 \(x_{\text{prompt}}\)，其 `[MASK]` 位置的词表概率为 \(P(v \mid x_{\text{prompt}})\)。人工为每个类别 \(c\) 定义一个标签词集合 \(V_c\)，预测时将该集合内所有标签词的概率求和：\(P(y=c \mid x)=\sum_{v\in V_c}P(v \mid x_{\text{prompt}})\)，取概率和最大的类别。训练时本文使用每个类别的首个标签词作为监督目标，在掩码位置计算交叉熵损失。与使用连续可学习提示向量的 Prompt Tuning、Prefix-Tuning 和 P-Tuning v2 不同，Hard Prompt 本身不会减少 BERT 的可训练参数；它仍然更新整个 BERT 和语言模型输出头。因此本文将 Hard Prompt 与全量微调放在同一数据、同一基座下比较，并如实报告参数量、错误分布与训练开销，而不预设它必然具有参数效率优势。

### 2.4 本章小结

本章梳理了本文所用方法的理论基础：Transformer 的自注意力编码器为 BERT 提供了序列建模能力；BERT 的双向预训练与掩码语言模型使通用语言表示能够通过微调适配下游分类任务；中文全词掩码预训练针对中文子词特点改进了预训练目标；Prompt 微调则把分类任务转化为掩码位置的标签词预测问题。Hard Prompt 与连续提示在可训练参数和实现方式上存在区别，本文实验只采用 Hard Prompt，且两种对比模型均更新 BERT 全部参数。上述理论与方法为第 3 章的数据构建和第 4 章的 E1/E2 实验设计提供了依据。

---

## 第 3 章 数据集与预处理

### 3.1 数据来源、许可与抽样

本文实验数据来自 GitHub 上许可证明确的公开中文评论数据集。上游仓库为 `tyqiangz/multilingual-sentiment-datasets`（<https://github.com/tyqiangz/multilingual-sentiment-datasets>），仓库根目录采用 **Apache License 2.0**，本地许可证副本保存于 `data/raw/LICENSE_APACHE-2.0.txt`。本文固定使用提交 `0f4d140251eda600db2be6ecd8f92dce454be2b7` 下的 `data/chinese/` 中文子集，其 `source` 字段均为 `amazon_reviews_multi`，即多语言亚马逊评论语料的中文部分。聚合仓库 README 声明其仅汇总各原始数据集，版权归原作者所有，因此本文同时记录聚合仓库、固定提交、许可证与原始来源字段。

上游中文子集共 126,000 条：`train.csv` 120,000 条、`valid.csv` 3,000 条、`test.csv` 3,000 条；三个划分内 `negative / neutral / positive` 各占三分之一，原始标签均衡。原始 `text,label,source` 三列中没有缺失值或空文本。检查发现原始数据存在同一文本重复以及跨划分重叠，因此本文新增 `src/prepare_dataset.py` 完成以下可复现的构建步骤（随机种子 42）：

1. **标签编码**：`negative→0`、`neutral→1`、`positive→2`；
2. **全局精确去重**：对待检文本执行 `html.unescape`、连续空白合并、首尾去空格后作为去重键；同一文本若出现在多个划分中，按 `test > val > train` 的优先级仅保留一次，以防止训练集与测试集泄漏。全局共去除 2,701 条重复，剩余 123,299 条（train 117,319、val 2,982、test 2,998）；
3. **分层抽样**：在每个原始划分内按三类标签分别无放回随机抽样，train 每类 3,000 条、val 每类 500 条、test 每类 500 条。

最终得到 `data/raw/amazon_zh_reviews_12k.csv`：12,000 条、三类各 4,000 条；train 9,000 条（每类 3,000）、val 1,500 条（每类 500）、test 1,500 条（每类 500）。文件包含 `id,text,label,label_name,split,source,upstream_row` 字段，其中 `id` 与 `upstream_row` 可追溯到上游原始行，具体抽样统计保存在 `amazon_zh_reviews_12k.stats.json`。为控制普通 CPU 上的训练时间，同时保留足够样本量，后续实验使用该固定抽样版本；所有比较都基于同一份抽样文件。

### 3.2 输入数据的质量与分布

12k 三分类输入数据的情况如下：

| 项目 | 结果 |
| --- | --- |
| 总条数 | 12,000 |
| 标签分布 | 负面 4,000；中性 4,000；正面 4,000 |
| 划分分布 | train 9,000；val 1,500；test 1,500 |
| 缺失值 / 空文本 | 0 / 0 |
| 原始精确重复文本 | 0（已在 prepare_dataset.py 中全局去重） |
| 原始首尾空白 | 0 |
| 含数字 / 拉丁字母的评论 | 2,160 / 1,105 |
| 含 HTML 标签样式片段 / URL | 2 / 1 |
| HTML 实体（如 `&ldquo;`） | 0 |
| 字符长度最小 / 平均 / 中位数 / 最大 | 13 / 50.29 / 37 / 833 |

数据整体较干净，但仍有含数字、拉丁字母、条码/参数、少量 HTML 标签样式片段与 URL 的评论。为保证可复现性与不丢失潜在情感信息，本文不额外删除数字、拉丁字母、标点和 URL，只进行必要的规范化。由于本数据已不含 HTML 实体，`html.unescape` 在当前抽样上实际改变 0 条样本，但保留在预处理中以兼容 HTML 实体文本。另外，上游原始文本中的少量 HTML 标签样式片段未在本轮清理，可能成为噪声来源之一。

### 3.3 任务定义与标签映射

原始标签为三类，本文按既定研究范围将其转换为正向 / 负向二分类：

1. 剔除中性样本（`label == 1`）；
2. 正面标签 `2 → 1`，负面标签 `0 → 0`；
3. 沿用 `prepare_dataset.py` 已按原始划分分层抽样后的 `split` 列，不再重新随机划分。

二分类后的规模如下：

| 划分 | 负面 (0) | 正面 (1) | 合计 | 负面占比 | 正面占比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 3,000 | 3,000 | 6,000 | 50.00% | 50.00% |
| val | 500 | 500 | 1,000 | 50.00% | 50.00% |
| test | 500 | 500 | 1,000 | 50.00% | 50.00% |
| 合计 | 4,000 | 4,000 | 8,000 | 50.00% | 50.00% |

剔除中性样本后正负样本完全均衡。预处理后的 train / val / test 精确文本集合两两交集均为 0，且各划分内部无完全重复文本；验证集用于早停和模型选择，测试集仅在最终评价时使用一次。

### 3.4 文本清洗与统计

`src/preprocess.py` 对评论正文执行以下清洗，而 `prepare_dataset.py` 已完成去重与抽样：

1. **HTML 实体反转义**：调用标准库 `html.unescape`。当前 12k 抽样数据中未检出 HTML 实体，因此该步骤实际影响 0 条；
2. **空白规范化**：将连续空白符合并为一个空格，并去除首尾空白。抽样输入中有 2,144 条评论包含任意空白（包括正常的词间空格），清洗后保留有意义的单个空格；
3. **保留原有信息**：数字、拉丁字母、全角/半角字符和标点均不删除，交由 `bert-base-chinese` tokenizer 处理；未做停用词过滤、词干化或额外标签剥离。

清洗后数据统计：

| 划分 | 条数 | 正负样本数 | 字符长度最小 / 均值 / 中位数 / 最大 | 空文本 / 精确重复 |
| --- | ---: | --- | --- | --- |
| train | 6,000 | 3000 / 3000 | 13 / 51.09 / 37 / 799 | 0 / 0 |
| val | 1,000 | 500 / 500 | 17 / 48.28 / 36 / 347 | 0 / 0 |
| test | 1,000 | 500 / 500 | 18 / 49.90 / 35 / 715 | 0 / 0 |

使用 `bert-base-chinese` tokenizer 进行子词统计（不含特殊标记）：train 的 token 长度最小 12、均值 50.02、中位数 36、最大 788；val 为 16 / 47.24 / 36 / 343；test 为 10 / 48.67 / 34 / 668。若序列最大长度 `max_length=128`，E1 的评论正文预算为 126 个 token，train / val / test 中分别有 296 / 36 / 41 条评论会被截断。E2 的模板还需占用 21 个 token（含 `[CLS]`、`[SEP]`），因此评论正文预算降为 107 token，被截断条数增至 419 / 61 / 67；该差异将在第 5 章作为公平性限制讨论。

### 3.5 本章小结

本章说明了实验数据的可追溯来源与 Apache-2.0 许可，给出了从上游原始划分到 12k 三分类抽样版本的全局去重、跨划分防泄漏分层抽样流程，并明确了从三分类到二分类的剔除与标签映射规则。最终实验数据为 train 6,000、val 1,000、test 1,000，共 8,000 条且正负完全均衡；清洗后无空文本、精确重复或跨划分重叠。数据中的长评论、少量标签样式片段、数字/拉丁字母及 E1/E2 的 token 预算差异，为后续模型训练、比较分析与局限性讨论提供了依据。

---

## 第 4 章 模型与实验设计

### 4.1 整体技术路线

```mermaid
flowchart TD
    A[Apache-2.0 许可的公开中文评论数据] --> B[全局去重与分层抽样：prepare_dataset.py]
    B --> C[清洗、剔除中性、标签映射：preprocess.py]
    C --> D[沿用原始 split：train / val / test]
    D --> E[中文 BERT 全量微调基线 E1]
    D --> F[人工模板 + 标签词映射 Hard Prompt E2]
    E --> G[测试集评价与训练开销]
    F --> G
    G --> H[对比分析与误差分析]
```

### 4.2 基线模型：BERT 全量微调

基线模型采用中文预训练 BERT `bert-base-chinese` 作为编码器，在 `[CLS]` 位置的输出向量上接一个线性分类层（输出维度为 2），使用交叉熵损失函数进行端到端训练，模型全部参数均参与更新。

训练配置如下：

| 项目 | 设置 |
| --- | --- |
| 分类头 | `Dropout + Linear(hidden_size, 2)` |
| 损失函数 | 交叉熵损失（CrossEntropyLoss） |
| 优化器 | AdamW |
| 学习率 | 2e-5 |
| Batch size | 16（CPU 或显存不足时可用 `--batch-size 8`） |
| 训练轮数 | 最多 5 epoch |
| 最大序列长度 | 128 |
| 早停策略 | 验证集 Macro-F1 连续 2 轮不提升则停止，保存验证集最优模型；测试前重新加载最优 checkpoint |
| 学习率调度 | 线性衰减 + 预热（warmup ratio 0.1） |
| 权重衰减 | 0.01 |
| 随机种子 | 42 |

选择验证集 Macro-F1 作为早停和模型选择指标，是因为该指标同时考虑正负两类的精确率与召回率，比单一 Accuracy 更能反映类别均衡场景下的综合表现。

### 4.3 Prompt 微调模型

本文最终选用**人工模板 + 标签词映射（Hard Prompt）**。将评论填入包含 `[MASK]` 的模板，例如 `评论：{text}。总的来说，这条评论让人感到[MASK]。`，标签词映射暂定为 `正面 → 好 / 棒 / 赞`、`负面 → 差 / 烂 / 坏`，使用 `bert-base-chinese` 的掩码语言模型头（`AutoModelForMaskedLM`）在 `[MASK]` 位置预测标签词。

实现要点：

1. 先用 tokenizer 验证每个标签词是单个 token；若被拆成多个子词，改用单 token 标签词或取对应子词处理。
2. 训练目标是 `[MASK]` 位置对正确类别标签词的交叉熵；预测时将每类标签词集合在 `[MASK]` 位置的概率相加，取概率和较大的类别。
3. 模板与标签词为预先指定的单组方案，不参考测试集；本文未在验证集上做多模板搜索，最终只保留一个主模板做正式对比。
4. 该方案仍需更新 BERT 全部参数，与 P-Tuning v2 等仅训练少量连续提示的参数高效方法不同；本文重点验证该 Prompt 形式在效果和训练开销上的表现，不预设可训练参数一定更少。

实现代码见 `src/prompt_train.py`，配置见 `configs/prompt.yaml`。最终模板为 `评论：{text}。总的来说，这条评论让人感到[MASK]。`，标签词为 `负面 → 差 / 烂 / 坏`、`正面 → 好 / 棒 / 赞`，经 tokenizer 校验均为单 token。训练时截断只作用于评论正文，保证模板与 `[MASK]` 始终保留在序列内。本轮未做多模板候选对比，模板与标签词直接采用上述设定，后续可在验证集上补充对比。

### 4.4 评价指标

设 TP、FP、TN、FN 分别为真正例、假正例、真负例、假负例，则：

$$
\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}
$$

$$
P = \frac{TP}{TP + FP}, \quad R = \frac{TP}{TP + FN}, \quad F1 = \frac{2PR}{P + R}
$$

$$
\text{Macro-F1} = \frac{1}{2}\left(F1_{\text{负向}} + F1_{\text{正向}}\right)
$$

效率指标包括：可训练参数量及占比、各 epoch 训练计时与总训练计时。本文在 CPU 上训练，不报告 GPU 显存占用。

其中，Precision、Recall 和 F1 以正向类为正例计算，负向类指标同理可得；Macro-F1 为两类 F1 的算术平均。可训练参数占比定义为可训练参数量与模型总参数量之比；训练时间按每个 epoch 的训练循环计时累计（不含验证与模型保存）。所有指标均在测试集上计算一次，验证集指标仅用于模型选择。

### 4.5 实验环境与超参数

本机实验环境（2026-12-22 至 2026-12-23）：Windows；Python 3.14.5；PyTorch 2.12.0+cpu；Transformers 5.27.1；pandas 3.0.3；NumPy 2.4.6；scikit-learn 1.9.0；CUDA 不可用。新数据上的小样本冒烟测试（每 split 100 条、1 个 epoch）已重新通过；该冒烟结果不作为正式结果。

为保证对比公平，基线与 Prompt 微调实验满足：使用同一份新数据划分文件、同一 `bert-base-chinese` 基座和同一随机种子 42；使用相同的最大序列长度、batch size 与评价脚本；超参数不根据测试集调整；不进行多种子、多模板或消融实验。具体设置如下：

| 超参数 | E1 BERT 全量微调 | E2 Hard Prompt 微调 |
| --- | ---: | ---: |
| 学习率 | 2e-5 | 2e-5 |
| Batch size | 16 | 16 |
| 最大序列长度 | 128 | 128 |
| 训练轮数 | 最多 5，早停 patience=2 | 最多 5，早停 patience=2 |
| 权重衰减 | 0.01 | 0.01 |
| Warmup ratio | 0.1 | 0.1 |
| 可训练参数 | 全部 | 全部 |

正式实验均在新数据、CPU 上完成：E1 训练 4 个 epoch 后早停，训练计时累计 **10898.73 秒（约 181.6 分钟）**；E2 同样训练 4 个 epoch 后早停，训练计时累计 **12558.52 秒（约 209.3 分钟）**。计时均不含验证与模型保存，且为单次运行，CPU 负载波动会影响绝对数值。

### 4.6 本章小结

本章给出了数据准备、基线与 Prompt 微调的整体技术路线，说明了 BERT 全量微调、人工模板与标签词映射方案及 Accuracy、Precision、Recall、Macro-F1、参数量与训练计时等评价指标，并明确了相同数据和基座、相同随机种子和评价脚本的对比约束。E1 与 E2 均在 CPU 上使用新数据完成正式训练，为第 5 章的结果分析提供了统一口径。

---

## 第 5 章 实验结果与分析

> 本章所有正式数字均来自使用 Apache-2.0 新数据重新训练得到的 `outputs/e1/result.json` 与 `outputs/e2/result.json`；旧版京东数据结果已删除，不再使用。

### 5.1 实验设置

实验使用第 3 章构建的 8,000 条二分类中文评论数据：train 6,000（正负各 3,000）、val 1,000（各 500）、test 1,000（各 500），正负完全均衡。两次实验的基座模型均为 `bert-base-chinese`，`max_length=128`、`batch_size=16`、最多训练 5 个 epoch、`learning_rate=2e-5`、`weight_decay=0.01`、`warmup_ratio=0.1`、随机种子 42、优化器 AdamW、早停 patience=2。E1 使用 `AutoModelForSequenceClassification`（`num_labels=2`）；E2 使用 `AutoModelForMaskedLM`，模板为 `评论：{text}。总的来说，这条评论让人感到[MASK]。`，标签词为 `负面→差/烂/坏`、`正面→好/棒/赞`。每个 epoch 在验证集上计算指标并保存验证 Macro-F1 最优的 checkpoint；训练结束后重新加载最优 checkpoint，仅对测试集评估一次。

训练在 CPU 上完成（无可用 CUDA GPU），环境为 Windows、Python 3.14.5、PyTorch 2.12.0+cpu、Transformers 5.27.1。以下 Precision、Recall 均以正面类（label=1）为正例，Macro-F1 为负面、正面两类 F1 的算术平均。

### 5.2 基线模型 E1 结果

E1 在验证集第 2 个 epoch 取得最佳 Macro-F1（精确值 0.9379878456，四舍五入为 0.9380）；第 3、4 个 epoch 的验证 Macro-F1 略低于第 2 个 epoch，连续两轮未提升后在第 4 个 epoch 后触发早停。逐轮训练记录如下（最后一列列出验证 Macro-F1，保留四位小数）：

| Epoch | 训练损失 | 训练计时 / 秒 | 验证集 Accuracy | 验证集 Macro-F1 | 备注 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 0.2759 | 2334.37 | 0.9300 | 0.9300 | |
| 2 | 0.1186 | 2981.05 | 0.9380 | 0.9380 | 最优 checkpoint |
| 3 | 0.0614 | 2973.54 | 0.9380 | 0.9380 | 略低于 epoch 2 |
| 4 | 0.0393 | 2609.78 | 0.9380 | 0.9380 | 略低于 epoch 2，触发早停 |

加载第 2 个 epoch 的最优 checkpoint 后，E1 在 1,000 条测试集上的结果如下：

| 模型 | Accuracy | Precision（正面） | Recall（正面） | Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| E1 BERT 全量微调（`bert-base-chinese`，最优 epoch=2） | 0.9460 | 0.9646 | 0.9260 | 0.9460 |

测试集混淆矩阵（行=真实标签，列=预测标签，0=负面、1=正面）为 `[[483, 17], [37, 463]]`：正确 946/1,000 条，错误 54 条；其中 17 条负面评论误判为正面（负面类行内错误率 3.4%），37 条正面评论误判为负面（正面类行内错误率 7.4%）。4 个 epoch 的训练计时累计 **10898.73 秒（约 181.6 分钟）**，不含验证与模型保存。训练损失从 0.2759 持续下降至 0.0393，而验证集 Macro-F1 在第 2 轮后进入平台期并略有下降，说明继续训练没有带来泛化提升，早停与按验证集选择模型是必要的。

### 5.3 Prompt 微调模型 E2 结果

E2 同样在第 2 个 epoch 取得最佳验证 Macro-F1（精确值 0.9449986250，四舍五入为 0.9450）；第 3、4 个 epoch 的验证集 Macro-F1 分别为 0.9410 和 0.9400，均未超过第 2 轮，连续两轮未提升后在第 4 个 epoch 后早停。逐轮记录如下：

| Epoch | 训练损失 | 训练计时 / 秒 | 验证集 Accuracy | 验证集 Macro-F1 | 备注 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 0.3684 | 2931.05 | 0.9280 | 0.9279 | |
| 2 | 0.1307 | 3140.24 | 0.9450 | 0.9450 | 最优 checkpoint |
| 3 | 0.0735 | 3553.02 | 0.9410 | 0.9410 | 未超过 epoch 2 |
| 4 | 0.0379 | 2934.21 | 0.9400 | 0.9400 | 未超过 epoch 2，触发早停 |

加载第 2 个 epoch 的最优 checkpoint 后，E2 在 1,000 条测试集上的结果如下：

| 模型 | Accuracy | Precision（正面） | Recall（正面） | Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| E2 Hard Prompt 微调（`bert-base-chinese`，最优 epoch=2） | 0.9480 | 0.9516 | 0.9440 | 0.9480 |

测试集混淆矩阵为 `[[476, 24], [28, 472]]`：正确 948/1,000 条，错误 52 条；其中 24 条负面评论误判为正面（负面类错误率 4.8%），28 条正面评论误判为负面（正面类错误率 5.6%）。4 个 epoch 的训练计时累计 **12558.52 秒（约 209.3 分钟）**，不含验证与模型保存。该方案使用 `AutoModelForMaskedLM` 并更新 BERT 全部参数，可训练参数占比为 100%，并非参数高效微调。

### 5.4 对比分析

两种方法在同一数据划分、同一基座和随机种子下的测试集结果汇总如下（测试集 1,000 条，正负各 500）：

| 模型 | Accuracy | Precision（正面） | Recall（正面） | Macro-F1 | 正确 / 错误 | 测试集混淆矩阵 | 训练计时 |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| E1 BERT 全量微调 | 0.9460 | 0.9646 | 0.9260 | 0.9460 | 946 / 54 | `[[483,17],[37,463]]` | 10898.73 s（4 epoch） |
| E2 Hard Prompt 微调 | 0.9480 | 0.9516 | 0.9440 | 0.9480 | 948 / 52 | `[[476,24],[28,472]]` | 12558.52 s（4 epoch） |

从总体指标看，E2 的 Accuracy 为 94.80%，比 E1 的 94.60% 高 0.20 个百分点（1,000 条中多正确 2 条）；Macro-F1 由 0.945978 提高到 0.948000，绝对提高约 0.00202（0.202 个百分点）。这一差距很小，且只来自单次随机种子运行，不能据此认为 E2 具有统计显著或稳定的总体优势。验证集上 E2 的最优 Macro-F1 为 0.9450，比 E1 的 0.9380 高约 0.70 个百分点，与测试集上略优的方向一致，但同样不能替代显著性检验。

两类指标的权衡更明显：E2 的正面类 Recall 为 94.40%，比 E1 的 92.60% 高 1.80 个百分点，即多识别出 9 条正面评论（472 对 463）；但 E2 的 Precision 为 95.16%，比 E1 的 96.46% 低约 1.30 个百分点，因为负面被误判为正面从 17 条增加到 24 条。错误分布上，E1 的两类误判为 17 条负面→正面、37 条正面→负面，偏向漏判正面；E2 为 24 条和 28 条，两类错误数量更接近。这一现象可理解为两类模型在输出偏好上的差异：在本设置的结果中，Hard Prompt 的正面召回较高，而全量微调的正面类精确率较高；但本文未开展阈值调整实验，不能进一步确认这一解释。本文也没有保存逐样本预测与置信度，也没有做模板或标签词消融，因此不能进一步断言这种差异来自模板的哪一个组成部分。

训练开销方面，E2 四个 epoch 累计计时 12558.52 秒，E1 为 10898.73 秒，E2 多 1659.79 秒，相对增加约 **15.2%**。二者都更新全部约 1 亿级 BERT 参数（可训练参数占比均为 100%）；E2 的掩码语言模型输出头面向约 2.1 万词表、输出维度远大于二分类头，并且模板增加了输入 token。该计时是单次 CPU 运行记录，受 CPU 负载等因素影响，不能严格分解为各因素的净效应，但可以说明本实现中 Hard Prompt 并未降低训练成本。E2 的训练计时比 E1 高约 15.2%，在精度只小幅提升的情况下，是否值得取决于应用对正面评论召回与训练资源的重视程度。

![图5-1 E1 与 E2 训练过程曲线](figures/fig5-1_training_curves.png)

*图5-1 E1 与 E2 训练损失及验证集 Macro-F1 随 epoch 变化曲线（星标为各方法最优验证 epoch）*

![图5-2 E1 与 E2 测试集指标对比](figures/fig5-2_test_metrics.png)

*图5-2 E1 与 E2 在 1,000 条测试样本上的 Accuracy、Precision（正面）、Recall（正面）与 Macro-F1 对比（纵轴 0.80–1.00，已放大显示差异）*

![图5-3 E1 与 E2 测试集混淆矩阵](figures/fig5-3_confusion_matrices.png)

*图5-3 E1 与 E2 的测试集混淆矩阵；单元格为样本数，括号内为该真实类别行内的占比*

![图5-4 E1 与 E2 训练计时对比](figures/fig5-4_training_time.png)

*图5-4 E1 与 E2 四个 epoch 的训练计时累计对比（不含验证与模型保存开销）*

公平性与局限说明：E1 与 E2 使用相同的数据、基座、随机种子和主要超参数，但任务头与输入形式不同。E2 模板占用 21 个 token（含 `[CLS]`、`[SEP]`），评论正文预算为 107 个 token，而 E1 为 126 个；按 tokenizer 统计，清洗后的 train / val / test 中 E1 分别有 296 / 36 / 41 条评论被截断，E2 则分别有 419 / 61 / 67 条被截断，E2 的有效正文预算更小。模板与标签词只采用一组预先设定的方案，未在验证集上检索多模板，也未做多种子或显著性检验。因此上述结果仅代表该数据抽样、单一模板和当前算力环境下的单次实验，不能直接推广为“Hard Prompt 普遍优于全量微调”。

### 5.5 误差分析

本文只保存了逐轮聚合指标与混淆矩阵，没有导出逐样本预测和置信度，因此误差分析停留在类别层面：

1. **类别边界权衡**：E1 正确识别 483 条负面、463 条正面，正面 Recall 仅 92.60%，主要错误是 37 条正面被保守地判为负面；E2 正确识别 476 条负面、472 条正面，两类召回更接近（负类 95.2%、正类 94.4%），但负面被误判为正面的数量从 17 增至 24，使正面 Precision 下降。这可能与 E2 采用“正面相关标签词概率和”的分类边界有关，但缺少消融无法归因。
2. **错误类型推测与数据限制**：新数据来自亚马逊中文评论，从样本文本可见评论涉及书籍、日用品、服装等不同商品，但数据未提供品类字段，本文也未做品类分层分析；文本中包含反讽、转折、长评论及少量数字/URL/标签样式噪声，仅从混淆矩阵无法定量这些因素。长评论在 E1 中约 5% 训练样本超过 126 token，E2 约 7% 超过 107 token 预算，截断可能损失后文的关键情感线索，这一影响在两类错误中均可能存在。
3. **无法做的事**：没有逐样本置信度，不能开展阈值调整、错误案例分类、显著性检验或成本-收益曲线分析；这些属于后续工作，而不是本文已完成的实验。

### 5.6 本章小结

新数据上的正式实验显示：E1 与 E2 都在第 2 个 epoch 达到最优验证 Macro-F1 并在第 4 个 epoch 后早停；测试集上 E1 的 Accuracy 为 94.60%、Macro-F1 为 94.60%，E2 为 94.80% 和 94.80%，E2 略高约 0.20 个百分点但差异仅对应 1,000 条中的 2 条正确样本。E2 用精度换取更高的正面类召回，错误分布更均衡，但训练计时约多 15.2%，且仍为全参微调。单次随机种子、单一模板与较小的测试集决定了这些结论必须谨慎解释。

---

## 第 6 章 总结与展望

### 6.1 工作总结

本文围绕基于 BERT Prompt 微调的中文电商评论情感极性分析，完成了以下工作：

1. **可追溯数据构建与预处理**：将实验数据替换为许可证明确的 `tyqiangz/multilingual-sentiment-datasets` 中文子集（Apache-2.0，固定 commit `0f4d140251eda600db2be6ecd8f92dce454be2b7`，来源字段 `amazon_reviews_multi`）。从上游 126,000 条三分类评论出发，编写 `prepare_dataset.py` 进行全局精确去重（移除 2,701 条，跨 split 重复按 test>val>train 保留）和固定种子分层抽样，得到 12,000 条三分类数据（各 4,000）；`preprocess.py` 再剔除中性样本并映射为二分类，得到 train 6,000、val 1,000、test 1,000，共 8,000 条且正负完全均衡。清洗包括 `html.unescape`、连续空白合并与首尾去空格；最终各划分无空文本、无精确重复、无跨划分重叠。
2. **E1：BERT 全量微调基线**：以 `bert-base-chinese` 和 `AutoModelForSequenceClassification` 实现二分类，使用 `max_length=128`、`batch_size=16`、学习率 2e-5、权重衰减 0.01、warmup ratio 0.1、随机种子 42、早停 patience=2。模型第 2 epoch 取得最优验证 Macro-F1 0.9380，训练 4 epoch 后早停；测试集 Accuracy 94.60%、Macro-F1 94.60%、正面类 Precision 96.46%、Recall 92.60%，混淆矩阵 `[[483, 17], [37, 463]]`，训练计时累计 10898.73 秒。
3. **E2：Hard Prompt 微调**：使用同一 BERT 的 `AutoModelForMaskedLM` 与预先指定的模板和单 token 标签词映射；第 2 epoch 取得最优验证 Macro-F1 0.9450，训练 4 epoch 后早停；测试集 Accuracy 94.80%、Macro-F1 94.80%、正面类 Precision 95.16%、Recall 94.40%，混淆矩阵 `[[476, 24], [28, 472]]`，训练计时累计 12558.52 秒。
4. **统一口径的对比与结果核验**：E2 的测试 Accuracy 和 Macro-F1 比 E1 高约 0.20 个百分点（1,000 条中多正确 2 条），正面类 Recall 高 1.80 个百分点，但 Precision 低 1.30 个百分点；E2 两类错误更接近（24/28 对 17/37），但训练计时约多 15.2%，且两种方法都可训练参数占比 100%。这些结果均来自新数据重新运行的 `outputs/e1/result.json` 和 `outputs/e2/result.json`，第 5 章图表与结论也已同步更新。

### 6.2 不足与展望

1. **数据与任务范围有限**：本文只使用一个公开中文 Amazon 评论子集的 12,000 条分层抽样版本，并在预处理中剔除了 1/3 的中性样本，仅做评论级正负二分类，未利用三分类信息，也未进行方面级情感、强度或方面—评论联合分析。虽然新数据有明确 Apache-2.0 许可、固定提交和可追溯来源，但其平台、品类与语言风格仍有限，对其他电商中文评论的泛化能力未验证。
2. **统计稳健性不足**：受普通 CPU 算力和时间限制，E1、E2 各只使用随机种子 42 运行一次，没有多种子重复、置信区间或显著性检验，也没有做模板/标签词消融。本文观察到的 E2 约 0.20 个百分点优势只对应 1,000 条测试中的 2 条样本，不能当成稳定优势；验证集上二者最优值差约 0.70 个百分点，同样只是单次结果。
3. **公平性与方法定位**：两种方法共用数据、基座、随机种子和主要超参数，但任务头和输入形式不同。E2 模板占用 21 token（含 `[CLS]`、`[SEP]`），正文预算仅 107 token，E1 为 126 token；清洗后 train/val/test 中 E1 截断 296/36/41 条，E2 截断 419/61/67 条，E2 可见的正文信息更少。E2 仍更新全部参数（100%），使用词表级 MLM 头，并非参数高效微调，训练计时比 E1 多约 15.2%；计时为单次 CPU 观测，受负载影响。
4. **误差分析与外部验证不足**：只保存整体指标与混淆矩阵，未导出逐样本预测和置信度，无法定量分析反讽、转折、混合情感、长评论截断、标签噪声等误判来源；少量样本仍保留数字、拉丁字母、URL 或标签样式片段，本文未额外删除。也未开展跨数据集外部测试、鲁棒性实验或实际部署。

后续可从以下方向改进：保留中性类并探索三分类、方面级情感或有序强度分析，在多个公开中文评论数据集上检验泛化；使用多个随机种子、更多模板与标签词组合并报告均值、标准差和显著性；在严格控制正文 token 预算的条件下比较 P-Tuning v2、Prefix-Tuning、LoRA 等参数高效方法并尝试更小中文模型；导出逐样本预测和置信度，开展定量错例分析、外部验证与可交互演示系统。

---

## 参考文献

<a id="ref-1"></a>[1] 张紫琼,叶强,李一军. 互联网商品评论情感分析研究综述[J]. 管理科学学报, 2010, 13(6): 84-96.

<a id="ref-2"></a>[2] 王婷,杨文忠. 文本情感分析方法研究综述[J]. 计算机工程与应用, 2021, 57(12): 11-24.

<a id="ref-3"></a>[3] Zhou X. Sentiment Analysis and Machine Learning-based Classification of Online Consumer Reviews[J]. Journal of Economics, Business and Management, 2026, 14(4).

<a id="ref-4"></a>[4] 陈伍香,彭宁康,袁帅,等. 基于多头注意力LSTM的游客评论文本情感识别方法[J]. 信息技术, 2026(10): 22-28+33.

<a id="ref-5"></a>[5] 顾梅花,姚桂萍,傅宏欧青. BERT多层语义门控融合下古诗词问句意图识别方法[J/OL]. 西安工程大学学报, 1-9.

<a id="ref-6"></a>[6] 刘明,吴忠明,廖剑,等. 大语言模型的教育应用：原理、现状与挑战——从轻量级BERT到对话式ChatGPT[J]. 现代教育技术, 2023, 33(8): 19-28.

<a id="ref-7"></a>[7] Bai C, Chen Y, Mo J, et al. MD-GCN: Attention-fused multi-view dependency graph convolutional network for aspect-based sentiment analysis[J]. Information Sciences, 2027, 761: 124159.

<a id="ref-8"></a>[8] 姜富伟,刘雨旻,孟令超. 大语言模型、文本情绪与金融市场[J]. 管理世界, 2024, 40(8): 42-64.

<a id="ref-9"></a>[9] 赵京胜,张瑞奇,符淮俊,等. 基于双重解耦表征学习的多模态情感分析[J/OL]. 计算机工程与应用, 1-14.

<a id="ref-10"></a>[10] 李根,秦杰,罗婷,等. 基于文本主导与多任务协同的多模态情感分析[J/OL]. 计算机科学, 1-16.

<a id="ref-11"></a>[11] 彭森炀,何庆,杜逆索,等. 基于模态不确定性与跨模态冲突感知的多模态情感分析[J/OL]. 计算机系统应用, 1-13.

<a id="ref-12"></a>[12] 杨力,姜春雨,文腾,等. 面向多模态情感分析的文本语义引导多层次特征融合网络[J/OL]. 计算机工程与科学, 1-11.

<a id="ref-13"></a>[13] 刘远远,余丽琴,王胜士,等. 复杂场景下多模态情感分析算法综述[J/OL]. 计算机科学与探索, 1-24.

<a id="ref-14"></a>[14] Cheikhi B A, Nfaoui H E. GMT: A gated multimodal transformer for Arabic multimodal sentiment analysis[J]. Advanced Engineering Informatics, 2027, 77(P4): 105414.

<a id="ref-15"></a>[15] 李浩君,汪楠,黄土高坡,等. 语义引导下多层特征融合的在线学习弹幕情感识别研究[J/OL]. 浙江工业大学学报, 1-12.

<a id="ref-16"></a>[16] 刘舰,程祖超,陈谷雨. 基于BERT-VADER-LDA闭环决策模型的新能源汽车用户群体情感协同演化研究[J/OL]. 智能计算机与应用, 1-7.

<a id="ref-17"></a>[17] 党然,刘培德,王鹏. 基于决策者历史评论的代理意见群体共识酒店推荐方法[J/OL]. 中国管理科学, 1-14.

<a id="ref-18"></a>[18] 吕晓亚,刘芳. 基于直觉模糊集的中文教学评价文本挖掘方法研究[J]. 内江师范学院学报, 2026, 41(10): 121-126.

<a id="ref-19"></a>[19] 吴江,李秋贝,胡忠义,等. 基于IPA模型的乡村旅游景区游客满意度分析[J]. 数据分析与知识发现, 2023, 7(7): 89-99.

<a id="ref-20"></a>[20] 诸竹君,谢然成,郭志芳,等. 服务型制造技术创新与企业劳动要素市场势力——基于BERT语言模型的微观证据[J]. 中国工业经济, 2023(12): 135-152.

---

## 附录 A 代码与仓库结构

当前已实现 `src/prepare_dataset.py`（全局去重、跨 split 防泄漏和分层抽样）、`src/preprocess.py`、`src/dataset.py`、`src/train.py`、`src/prompt_train.py`、`src/plot_results.py`、`configs/baseline.yaml`、`configs/prompt.yaml`、`requirements.txt`。数据来源、Apache-2.0 许可证与固定上游提交见 `data/raw/README.md`；数据与运行命令见 README；新数据上的 E1/E2 结果、图表与日志均已重生成，结果来源为 `outputs/e1/result.json` 与 `outputs/e2/result.json`。

## 附录 B 完成情况核对清单

| 编号 | 事项 | 状态 |
| --- | --- | --- |
| 1 | 基座模型选择 | 已确定：`bert-base-chinese` |
| 2 | Prompt 微调方法 | 已确定：人工模板 + 标签词映射（Hard Prompt） |
| 3 | 数据来源与许可 | 已完成：Apache-2.0 的 `tyqiangz/multilingual-sentiment-datasets` 中文子集，固定 commit 并可追溯 |
| 4 | 数据划分 | 已完成：上游官方 split 内按标签分层抽样（seed=42）；预处理后 train 6,000 / val 1,000 / test 1,000，跨划分无重复 |
| 5 | 文本清洗规则 | 已完成：`html.unescape`、合并连续空白、去首尾空格；未额外删除数字、拉丁字母、标点或 URL |
| 6 | 训练环境与超参数 | 已记录实际 CPU 环境、E1/E2 超参数、早停轮次与训练计时（见 4.5、5.1–5.4 节） |
| 7 | 实验与结果填写 | 已完成：新数据 E1/E2 正式结果、图表、全文摘要与第 3–6 章均已更新 |
| 8 | 后续可选工作 | 未开展：多种子重复实验、模板/标签词消融、逐样本预测与置信度导出、外部数据验证 |
| 9 | 文献补充与核验 | 已完成初稿：参考文献采用指定的 20 条，正文以上角标标注并可点击跳转；正式提交前仍需按学校格式核对引用信息 |
