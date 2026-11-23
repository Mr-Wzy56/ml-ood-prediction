# OOD Detection and Selective Prediction

Course project: **Teaching an Image Classifier to Know What It Does Not Know**.
We train separate CIFAR-adapted ResNet-18 classifiers on CIFAR-10 and CIFAR-100 and evaluate OOD detection on SVHN and DTD.

## Third-stage progress

The repository now includes the third-stage source snapshot, tests, measured result tables, archived selection protocols, and the revised one-page report.

- [One-page progress report](reports/pre3/progress_report3_final.pdf)
- [Complete measured results: 14 model/score pairs per task](reports/pre3/all_results.csv)
- [Reproduction instructions](README_PRE3.md)
- [Final OOD-first protocol](reports/pre3/evidence/protocol_ood.json) and [selection lock](reports/pre3/evidence/selection_lock.json)
- [Archived training log](reports/pre3/evidence/training.log) and [remote test log](reports/pre3/evidence/tests.log)

All ten new runs add five epochs to the corresponding Standard checkpoint. The suite compares CE-only, Energy with sequential/frozen BN, and Outlier Exposure (OE) at weights 0.1/0.5. CE and both OE variants freeze BN running statistics. Both tasks selected OE(0.5)+MSP using development/auxiliary-validation AUROC before this stage's test re-evaluation.

On CIFAR-10, the selected detector improves AUROC/FPR95 over Standard and CE-only controls, with lower classification accuracy. CIFAR-100 improves on SVHN but loses DTD AUROC and accuracy. These are exploratory single-seed results, not a claim of improvement on every reliability metric. SVHN/DTD and the original ID holdout were already inspected in Milestone 2.

The Tiny ImageNet exclusion loader now strips inline comments and rejects unknown classes. The archived Milestone 2 loader removed zero classes despite the intended exclusions. The corrected full pools contain 88,500/80,500 images for CIFAR-10/100 before holding out auxiliary classes. Historical Milestone 2 files are retained unchanged and must be read with this correction.

## Run and reproduce

Install a compatible PyTorch/torchvision build for the GPU image, then:

```bash
python -m pip install -r requirements-pre3.txt
python -m unittest discover -s tests -v
python -u -m src.pre3_diagnose
python -u -m src.pre3_train
python -u -m src.pre3_select_ood
python -u -m src.pre3_evaluate
```

These commands require the datasets and historical checkpoints described in [README_PRE3.md](README_PRE3.md). The tests include dataset-dependent and CUDA-dependent checks; they are not a data-free CPU-only suite. The new training/evaluation scripts expect CUDA. This repository does not include datasets, model weights or raw logits. Published CSVs and logs support inspection, but independently recomputing the reported metrics requires the separate reproducibility archive or rerunning the experiments.

The canonical submitted report is `reports/pre3/progress_report3_final.pdf`. `src.pre3_report` generates a draft from local run outputs; review its wording and repository references before using it as a replacement.

## Historical stage

[Milestone 2 report](runs/pre2_milestone_report.md) and [results](runs/results_summary.csv) remain available. `src.train` / `src.evaluate` are the earlier training/evaluation entry points; third-stage experiments use `src.pre3_*`.

This repository is for coursework and experimentation, not a production system.
