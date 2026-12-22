# 开题报告提纲（初稿）

> 说明：本文件是内容初稿，章节顺序和字数请按学校模板调整。标注【待确认】【待补充】的内容不要直接当成定论，需结合导师意见、学校要求和实际检索到的文献完善。

## 一、选题背景与意义

【可直接改写使用】

随着电商平台的发展，商品评论数量快速增长。消费者在购买前会参考其他用户对商品的评价，商家也需要从大量评论中了解用户满意度。人工逐条阅读评论成本较高，因此使用自然语言处理技术自动判断评论的情感倾向具有实际应用价值。

传统方法通常需要对预训练语言模型进行全量微调，需要更新模型的大部分参数。Prompt 微调将任务重新表述为更接近预训练目标的形式，或在输入端引入可学习的连续提示，使模型在较少可训练参数或较少标注样本的条件下适应下游任务。本课题拟以中文电商评论为对象，研究基于 BERT 的 Prompt 微调方法，并与全量微调进行对比，分析其效果和适用条件。

【意义可从以下角度展开：】

1. **应用意义**：为电商评论的情感倾向分析提供一种可复现的方法和实验结果。
2. **方法意义**：比较 Prompt 微调与全量微调在小规模中文情感分类任务上的准确率和参数效率。
3. **学习意义**：完成从数据、模型、实验到论文写作的完整毕业设计训练。

## 二、国内外研究现状

建议分三条线索写，每条约引用 2–4 篇文献：

1. **预训练语言模型与中文 BERT**：介绍 Transformer、BERT 及其中文预训练模型（如中文全词掩码 BERT）。
2. **Prompt 学习与参数高效微调**：介绍 Hard Prompt、Prompt Tuning、Prefix-Tuning、P-Tuning / P-Tuning v2 等代表方法，区分“模板/标签词”路线与“连续提示”路线。
3. **中文情感分析与电商评论**：介绍中文情感分类任务、常用数据集和评价指标，说明现有方法中仍可改进或值得比较的问题。

【待补充】：每篇文献的研究方法、主要结论、局限，以及与本课题的关系。引用前请通过 CNKI、Google Scholar 等渠道核对作者、出处和年份。

## 三、研究内容与目标

### 研究内容

1. **数据准备**：选用 Apache-2.0 许可的公开中文评论数据集，完成全局去重、分层抽样、文本清洗与标签映射，并沿用官方 train / val / test 划分避免泄漏（实际采用的数据、抽样统计与许可见论文第 3 章和 `data/raw/README.md`）。
2. **基线模型**：基于中文预训练 BERT 模型实现全量微调基线，记录准确率、F1 和训练开销。
3. **Prompt 微调**：从以下路线中选择一种深入实现：
   - 人工设计 Prompt 模板 + 标签词映射；或
   - 基于连续提示的 P-Tuning v2 / Prefix-Tuning / Prompt Tuning。
4. **对比与评价**：在同一数据划分、同一基座模型下比较基线与 Prompt 微调，分析结果差异并总结原因。

### 研究目标

- 完成一套可复现的数据处理和实验代码。
- 在测试集上报告 Accuracy、Precision、Recall、Macro-F1 等指标。
- 比较可训练参数比例、训练时间或显存占用等效率指标。
- 撰写符合学校要求的毕业论文并完成答辩。

## 四、技术路线与研究方法

```text
公开中文评论数据（Apache-2.0，官方分成）
        │
        ▼
全局去重、分层抽样、清洗、标签映射
        │
        ├──▶ 中文 BERT 全量微调（基线）
        │
        └──▶ Prompt 微调（模板 + 标签词 / 连续提示）
        │
        ▼
在测试集上计算准确率、F1 与参数效率指标
        │
        ▼
对比、误差分析与结论
```

【待确定】：最终使用的基座模型、Prompt 方法、数据集和训练环境。建议开题时与导师确认，避免范围铺得过大。

## 五、关键问题与可行性

1. **关键问题**：Prompt 模板或连续提示的设计如何影响分类效果；Prompt 微调相比全量微调节省多少可训练参数；少样本条件下是否更有优势。
2. **数据可行性**：优先选择公开且可获取的数据集；在论文和仓库中写明来源与许可，不提交原始数据到 Git。
3. **算力可行性**：优先使用较小规模的中文 BERT 基座，必要时借用学校或云端 GPU。
4. **风险与备选**：如果某种 Prompt 方法复现效果不佳，可保留基线结果并分析原因，同时用另一条 Prompt 路线作为补充或替代。

## 六、进度安排

| 阶段 | 时间 | 主要任务 |
| --- | --- | --- |
| 开题阶段 | 当前 | 文献调研、确定研究内容和技术路线、完成开题报告与答辩 |
| 数据阶段 | 开题后第 1–3 周 | 获取数据集、数据清洗、划分和统计 |
| 基线阶段 | 开题后第 4–6 周 | 复现 BERT 全量微调基线 |
| Prompt 阶段 | 开题后第 7–10 周 | 实现 Prompt 微调并开展对比实验 |
| 分析阶段 | 开题后第 11–13 周 | 补充实验、误差分析、绘制图表 |
| 论文阶段 | 开题后第 14–16 周 | 撰写论文、修改定稿、准备答辩 |

【待调整】：请按学校的毕业设计时间节点改成具体日期。

## 七、预期成果

1. 毕业设计论文 1 篇。
2. 包含数据预处理、训练和评价代码的 GitHub 仓库 1 个。
3. BERT 全量微调与 Prompt 微调的对比实验结果和图表。
4. 开题报告、中期检查报告和答辩材料等过程性文档。

## 八、参考文献候选

> 以下为与方法相关的入门文献候选，最终格式需按学校要求并自行核对。建议通过知网、Google Scholar 等补充近年中文情感分析文献。

1. Devlin J, Chang M W, Lee K, et al. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding[C]. NAACL-HLT, 2019.
2. Cui Y, Che W, Liu T, et al. Pre-training with Whole Word Masking for Chinese BERT[J]. IEEE/ACM Transactions on Audio, Speech, and Language Processing, 2021.
3. Li X L, Liang P. Prefix-Tuning: Optimizing Continuous Prompts for Generation[C]. ACL, 2021.
4. Lester B, Al-Rfou R, Constant N. The Power of Scale for Parameter-Efficient Prompt Tuning[C]. EMNLP, 2021.
5. Liu X, Ji K, Fu Y, et al. P-Tuning v2: Prompt Tuning Can Be Comparable to Fine-tuning Universally Across Scales and Tasks[EB/OL]. arXiv:2110.07602, 2021.
6. Houlsby N, Giurgiu A, Jastrzebski S, et al. Parameter-Efficient Transfer Learning for NLP[C]. ICML, 2019.
