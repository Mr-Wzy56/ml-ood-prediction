# 最终交付：先读这个文件

本地完整包的材料位于 `deliverables/oe_final/`；仓库浏览时，同一材料目录对应 `reports/final/`。

主结论：从头联合 OE 在 CIFAR-10 / CIFAR-100 的 SVHN、DTD 四组测试上，MSP和Energy的同分数比较均提高AUROC、降低FPR95；ID 准确率分别下降 0.35 / 1.03 个百分点。主表分为MSP和Energy两块；只在同一种分数内部比较CE与OE。

## 文件怎么用

- 正式提交：`deliverables/oe_final/Final_Report_OE.pdf`，LaTeX 编译，严格两页。
- 报告编辑：`deliverables/oe_final/latex/main.tex`。把整个 latex 文件夹上传 Overleaf，编译器选 pdfLaTeX；`tables/` 里是可编辑三线表。`supplement.tex` 是独立补充材料，不计入两页正式稿，勿与正文合并提交。
- 正式汇报：`deliverables/oe_final/Final_Presentation_OE.pptx`；同名 PDF 用于预览或备用。白底、黑字、少量红色强调，采用 Nature-inspired 研究汇报版式，非官方 Nature 模板。
- 主讲只用前六页，目标五分钟。第7–9页为收敛、权重选择、MSP bootstrap 问答备份，不放进五分钟主讲。
- `5分钟英文讲稿.md` / `5分钟逐页讲稿.docx` / `中文逐页提示.md` 用于排练；`答辩问答.md` 用于准备提问。
- `Supplement_OE.pdf`、`evidence/`、`all_results.csv` 提供补充证据。图见 `figures/`，PNG 便于编辑，PDF 便于矢量排版。

## 是否还需要补实验

按本次已声明的本科课程范围，无需再训练或增加方法。现有证据包括：两项任务的收敛 CE、每批都含 OE 的从头联合模型、MSP与Energy各自同分数下的四组完整测试、分类代价、示例、MSP分布（暂不展示Energy直方图）、ID UMAP、失败权重记录和复现证据。新增的 1,000 次成对 bootstrap 中，四组 AUROC 增量的95%区间均高于0。它只检查固定模型下图片抽样的稳定性，不能替代多随机种子。

若要宣称跨训练seed稳定、推广到更多未知域，仍需多seed和新的OOD数据；本次报告明确不作这些主张。不应为追求更好数字继续使用已观察的测试集选配置。

## 对照老师的要求

| 要求 | 本次交付 | 核查结论 |
|---|---|---|
| 4–6分钟，约5分钟 | 六页主讲，300秒安排，约545词 | 脚本设计满足；实际时长需排练确认 |
| 最多两页报告 | LaTeX正式PDF | 已编译并确认两页 |
| 可复现代码仓库链接 | 正式报告、末页PPT、README | 已提供最终分支链接 |
| 讲完整项目 | 问题→早期困难→修正→OE→结果 | 主讲第1–6页覆盖 |
| 困难和解决办法 | 过滤bug、短基线、ID–OOD权衡 | 第6页及报告第5节 |
| 分享学到什么 | 检查数据、强基线、统一分数、如实报告代价 | 第6页及讲稿 |
| 完成工作的证据 | 指标、训练与选择记录、预测、权重、代码、图 | 完整包附SHA256清单 |
| 按时提交 | 小组按课程实际截止时间提交 | 不能由文件生成替代 |

评分中的报告质量、展示质量和项目整体水平最终由老师判断；此核对只确认要求覆盖，不承诺分数。

## 必须讲准确的细节

1. FPR95按原文OOD正类：约95%异常召回时，正常样本的误报率。旧报告的ID召回95%是另一口径，不能直接比较旧FPR数值。
2. 演示阈值则由ID校准集设置、目标保留95%正常样本。它与主表FPR95不是同一操作点。
3. C10 / C100最终OE权重为0.5 / 0.02。C100大权重不能满足开发准确率约束，所以按验证结果降低权重；未按每个测试集单独挑模型。
4. C100开发约束是下降不超过1个百分点，最终测试实际下降1.03个百分点，两个数据集的差异要如实说明。
5. C10运行120轮通过平台检查，但按预先规定的验证规则选中第80轮；C100选中第120轮。完成收敛检查与回选验证最佳checkpoint是两个步骤。
6. 主表同时列出MSP与Energy，每块只比该分数下的CE/OE；暂不展示Energy直方图。Energy置信度采用-E=logsumexp(logits)，T=1。无KNN、Fashion-MNIST主结果。
7. UMAP保留全部样本和原坐标，颜色只表示真实类别；不能用二维簇距离证明OOD提升。
8. 一个seed，两个历史OOD基准，不声称新算法、SOTA或完整复现原论文最优数值。

## 本地复核与重建

在解压后的项目根目录执行：

```bash
pip install -r requirements-check.txt
python -m src.oe_verify_scores
```

此命令无需GPU、数据或权重。从零准备实验数据执行 `python -m src.oe_fetch_data`；数据版本、格式与SHA256均固定。训练和图表重建见 `README_OE_FINAL.md`。完整包含四个最终权重、原始logits、UMAP缓存和固定划分，不含原始数据集及全部中间checkpoint。

完整材料重建：安装Python依赖、TeX Live（含latex-extra）及LibreOffice后运行 `python -m src.oe_finalize`。编辑报告只需Overleaf/pdfLaTeX，不需要训练环境。版本和校验见 `SHA256_MANIFEST.json`、`publication_receipt.json` 及包外SHA256记录。
