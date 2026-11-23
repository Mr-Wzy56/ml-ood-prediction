# Pre3：小预算诊断与改进实验

> 仓库发布说明（2026-11-23）：当前源码已同步。已保存的结果与协议在 [reports/pre3/](reports/pre3/)，最终修订的一页报告为 [progress_report3_final.pdf](reports/pre3/progress_report3_final.pdf)。下文 `runs/pre3/` 指 AutoDL 的运行时目录，权重、数据、原始 logits 和 environment_freeze.txt 不包含在 Git 仓库中；检查既有结果可使用 reports/pre3 的静态证据，完整复算需要另行准备数据与历史 checkpoint。报告生成器输出草稿，不能自动替代人工修订的最终报告。


本阶段保持 CIFAR ResNet-18、原 45k ID 训练划分和 seed=42。每个新训练变体从同一 Pre2 Standard checkpoint 出发，额外训练 5 epoch。目标是交付相对 Pre2 的可核查进展；强 baseline、多 seed、新 OOD 数据和更多消融留到 Pre4。

## 环境与数据

```bash
python -m pip install -r requirements-pre3.txt
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
```

参考 `runs/pre3/environment.json` 与 `environment_freeze.txt`。需要已有 CIFAR-10/100、Tiny ImageNet 训练目录、SVHN/DTD parquet。CIFAR 可用 torchvision 获取；Tiny ImageNet train 放入 `data/tiny-imagenet-200/train/`，SVHN/DTD parquet 分别放入 `data/_parquet/svhn_test.parquet` 与 `dtd_test.parquet`。原 AutoDL 实例的数据来源记录在运行归档的 `runs/DATA_PREPARATION.md`，不包含在本代码快照中；下载脚本见 `src/download_datasets.py` 与 `src/prepare_data.py`。不在实验脚本中自动重新下载数据。

输入 checkpoint：

- `runs/cifar10-baseline/best.pt`
- `runs/cifar100-baseline/best.pt`
- 历史对照还需要 `runs/cifar10-energy-ft2/best.pt`、`runs/cifar100-energy-ft4/best.pt`。

## 已实施的关键修正

1. 排除清单支持行内注释，缺失文件和不存在的类别报错。归档代码的整行字符串匹配未真正排除类；证据见 `runs/pre3/exclusion_audit.json` 和 `evidence/`。
2. Pre3 明确保存 ID train/development/calibration 索引；独立留出 Tiny ImageNet 类别验证异常泛化。
3. 原 `src/evaluate.py` 读取 checkpoint 划分 seed，避免非 42 seed 的阈值集错配；本阶段仍为 seed=42。
4. 新的训练与评估在 `src/pre3_*.py`，原 Pre2 训练脚本保留用于解释历史实现。

## 固定实验协议

- ID：45,000 train、3,000 development、2,000 calibration，后两者来自原 5,000 validation。
- CIFAR-10 辅助：过滤后 177 类 / 88,500 张，其中 142 类 / 71,000 张训练，35 类 / 17,500 张验证。
- CIFAR-100 辅助：过滤后 161 类 / 80,500 张，其中 129 类 / 64,500 张训练，32 类 / 16,000 张验证。
- 5 个变体：CE-only frozen BN；Energy sequential BN；Energy frozen BN；OE frozen BN 权重 0.1 和 0.5。
- 共同设置：5 epoch，SGD lr=0.001、momentum=0.9、wd=5e-4、cosine schedule、batch=128。
- Energy 权重 0.005，margin=(-5,-1)。冻结 BN 只冻结 running statistics，affine 参数仍学习。
- 用户在最终测试前明确 OOD 为主指标，因此最终统一使用每个新方法第 5 epoch 的 checkpoint，再用辅助验证集 AUROC 选择模型及 MSP/Energy 分数，FPR95 用于并列比较。accuracy/AURC 是辅助结果，不再决定主模型。训练时产生的旧规则 provisional best checkpoint 仅保留作审计，最终评估使用独立的 `ood_final.pt`。
- 最终选定方法在 `selection_lock.json` 中、在测试前冻结。所有变体均报告。
- 温度由 ID calibration 的 NLL 拟合；OOD 主表使用原始 logits，T_score=1。

## 执行顺序

在包含上述数据和原 checkpoint 的项目根目录运行：

```bash
python -m unittest discover -s tests -v
python -u -m src.pre3_diagnose
python -u -m src.pre3_train
python -u -m src.pre3_select_ood
python -u -m src.pre3_evaluate
python -m src.pre3_numerical_audit
python -m src.pre3_umap
python -m src.pre3_figures
python -m src.pre3_report
python -m src.pre3_acceptance
python -m src.pre3_package
```

执行时建议将 stdout/stderr 重定向到独立日志，现有日志在 `runs/pre3/logs/`。训练对已完成目录直接读取结果；若检测到未完成的 history 则停止，避免覆盖证据。**从头复现请使用新目录中的项目副本，只放源代码、数据和原 checkpoint，不复制 `runs/pre3/`。** 当前脚本保存 last checkpoint 及优化器状态用于诊断，但没有实现自动断点续训；中断后需保留原目录并在干净副本重跑该小预算套件。

不建议直接重新运行旧 `aggregate_results.py` 来生成 Pre3 图，因为它固定使用旧 ft2/ft4。

## 输出与验收

- `deliverables/pre3/`：中文汇报说明、PPT提纲、问答、英文一页报告 PDF/DOCX、完整结果 CSV/Markdown、PNG/PDF 图片。
- `runs/pre3/`：原训练协议及 OOD 优先修订协议、划分、开发集历史、模型选择锁、checkpoint、原始 logits、测试结果和验收结果。
- `src/pre3_acceptance.py`：检查划分、选择锁、checkpoint 哈希、logits 重算指标、温度不改变分类结果、历史 accuracy 复核等。
- `src/pre3_package.py`：打包轻量汇报材料和包含代码/证据/必要权重的复现包；不包含原始数据。

AURC 使用所有 top-k 风险的均值，ties 保持样本顺序。Risk@95% 是测试排序曲线上的同覆盖率评估；实际拒绝阈值来自 calibration，实际 test coverage 另报。FPR95 来自 ID-positive 测试 ROC，不等同于校准阈值下的 OOD 接受率。

## 第四阶段保留项

更长且充分训练的 CE baseline、至少三个训练 seed、新的独立 OOD 测试集、数据过滤的单变量消融、margin 数据尺度适配、CIFAR-10-C 和最终演示。第三阶段不宣称稳定显著优于 baseline，也不把新方法与 Pre2 的差值全部归因于某一个修复。
