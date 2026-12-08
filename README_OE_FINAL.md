# OE-focused final project

主结果同时展示MSP与Energy，分块比较收敛CE与OE，只进行同分数比较。模型与checkpoint选择仍使用原有辅助验证MSP，不因展示Energy而重新选模型。主表FPR95遵循原文§4.1：OOD为正类，约95% OOD召回时的ID误报率；历史ID召回95%口径单独保留。SVHN、DTD 为历史基准；不宣称全新盲测。主报告只保留接受/拒绝演示、同分数指标、MSP分布（暂不展示Energy直方图）和ID UMAP。

最终重点版本为从随机初始化开始联合训练 CE+OE。官方仓库的主脚本采用先 ID 预训练再微调；原文附录 C 也验证了从头联合训练。本项目对应附录 C 的设置，但网络与辅助数据仍有差别，不宣称完整数值复现。`oe_paper_finetune.py` 是需要时使用的原文式参照，必须等父 ID 模型通过收敛检查。

## 数据与依赖

项目根目录执行 `pip install -r requirements-final.txt`。最终实验使用特定parquet格式及Tiny重建方式；不要用旧starter下载器替代。先执行 `python -m src.oe_fetch_data`，它下载CIFAR、固定版本的Tiny/SVHN/DTD parquet及300K图片，并校验SHA256、重建Tiny目录。已有数据可运行 `python -m src.oe_fetch_data --verify-only`。若环境无法连接主站，可显式指定 `--endpoint https://hf-mirror.com`；仍须通过相同字节校验。作者300K来源：
`https://people.eecs.berkeley.edu/~hendrycks/300K_random_images.npy` → `data/300K_random_images.npy`。

parquet来源的不可变commit、大小及SHA256保存在 `references/oe_original/data_sources.json`，类序映射 `data/_parquet/tiny_wnids.json` 随代码提供。下载器会拒绝不匹配文件，不会静默替换实验数据。

`python -m src.oe_revision_prepare` 检查数据、移除与全部 CIFAR train/test 及辅助验证像素完全重复的图片。本次保留299,963张，剔除37张；不保证语义完全不重叠。固定ID划分随代码提供，300K文件及原始数据不包含在压缩包中。

## 运行

统一设置 `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4`。

1. `python -m unittest discover -s tests -p 'test_oe*.py' -v`
2. `python -u -m src.oe_scratch --mode ce`：纯ID、随机初始化，先C100再C10。
3. `python -u -m src.oe_scratch --mode oe --weight .5`：同样初始化和ID批次，第一轮起联合OE。最终CIFAR-10使用0.5；CIFAR-100另运行 `python -u -m src.oe_scratch --mode oe --weight .02 --tasks cifar100`。验证过程中也比较了CIFAR-100的0.1，失败配置保留日志。
4. 等待每个实际运行模型通过收敛检查，再运行 `python -m src.oe_scratch_select`，按开发准确率门槛、辅助验证MSP排序写入选择锁。
5. `python -m src.oe_scratch_evaluate`：选定后才评估ID test/SVHN/DTD，另在ID calibration拟合阈值；MSP和Energy成对保存，主表分别展示MSP与Energy。
6. `python -m src.oe_export_scores`、`python -m src.oe_verify_scores` 导出并独立复核证据；`python -m src.oe_scratch_umap`：10,000张C10全部ID测试图、512维分类前特征、无监督UMAP，标签只上色。
7. 最终正式版本运行 `python -m src.oe_finalize`：生成 Nature-inspired 图表/PPT、LaTeX报告、讲稿及要求核对；旧 `oe_scratch_materials` 仅为早期草稿生成器，不要用它覆盖最终版。
8. `python -m src.oe_scratch_package`：生成一个完整的 `deliverables/final_oe_complete.zip`，包含材料、LaTeX、代码、权重与证据并校验。

本次最终两项任务均为固定权重、从头联合OE，无额外BN适配。具体以 `selection_lock.json`、该模型config和附带实验说明为准，不能用未实际运行的配置代替结果。

## 收敛与复现

每个新模型先100轮余弦退火，再至少20轮最低学习率验证。比较相邻10轮训练ID交叉熵和开发指标；尚有明显改善就继续，最多60轮低学习率验证，达到预算仍未通过时不会声称收敛。该检查是可操作的平台判据，不证明全局最优。具体阈值在 `id_converge.plateau`。

数据常驻GPU，裁剪/翻转与通常CIFAR增强分布相同，已做独立语义检查。CE与OE使用独立于异常采样的相同ID随机生成器、同一初始化、相同优化器和日程。使用AMP与channels_last加速，参数/验证为float32。日志保存全部 epoch、检查点、收敛诊断；完整epoch边界支持恢复。跨硬件/库版本不承诺逐比特相同。

主表checkpoint按开发集门槛和辅助验证选，不能按每个测试集挑选。ID准确率的实际代价由测试结果报告，不能因为开发门槛是1个百分点就声称测试必定相同。恢复选择锁后修改配置需在新目录实验。

复现包包含选定CE/OE权重、原始logits、UMAP特征坐标、配置和历史，不包含全部中间候选权重；重跑完整选择需要在干净目录训练，保留原始证据。

## 演示

`python -m src.oe_scratch_demo your_image.png --task cifar10 --model oe`

阈值来自2,000张ID校准集，输出分数、接受/拒绝和类别索引。汇报示例为明确选择的说明性图片，元数据保存索引；总体结论只使用完整测试集。

## 快速复核（无需GPU、数据或权重）

安装 `pip install -r requirements-check.txt` 后执行 `python -m src.oe_verify_scores`。本地材料使用 `deliverables/oe_final/evidence/scores`，仓库发布版使用 `reports/final/evidence/scores`；命令会自动识别。主评分固定MSP，并分别复核论文口径与历史口径。

最终主讲为6页英文，按约五分钟设计，约5分钟（4–6分钟要求）；另有3页备份、中文逐页提示和问答。提交稿最多2页，仓库链接为 https://github.com/Mr-Wzy56/ml-ood-prediction/tree/final-oe-20261208 。

## LaTeX 与正式材料重建

正式报告源在 `deliverables/oe_final/latex/`（仓库中为 `reports/final/latex/`）。把整个文件夹上传Overleaf，选择pdfLaTeX、主文件main.tex即可；表格为 `tables/*.tex` 的booktabs源。`supplement.tex`独立于两页正式报告。

本地编译需要TeX Live：`texlive-latex-base texlive-latex-recommended texlive-fonts-recommended texlive-latex-extra`；PPT渲染需要LibreOffice Impress与Arial或Liberation Sans。`python -m src.oe_finalize`按固定输入重建所有正式材料，`python -m src.oe_delivery_review`检查报告页数、PPT渲染文字、可编辑表格及主结果一致性。完整重建需要完整复现包中的runs证据；仅编辑报告不需要训练环境。

新增 `python -m src.oe_bootstrap` 对已锁定模型作1,000次成对分层bootstrap，量化测试图片抽样下AUROC增量的不确定性。它不重新选模型、不增加训练seed，不替代跨seed验证。结果在 `evidence/bootstrap_results.json` 和补充材料中。

PPT中的全部结果表、权重表和bootstrap表均为真正LaTeX编译后裁切的高清截图，编辑请修改 `latex/tables/*.tex` 后重建。PNG与PDF在 `figures/tables/`，编译溯源及哈希在 `evidence/table_rendering.json`；不使用AI生图绘制表格。

当前版本按要求撤下Energy直方图：报告和PPT仅展示MSP直方图及ID UMAP，主表仍包含独立Energy区块。完整压缩包不包含被撤下的Energy直方图文件。
