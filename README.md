# Teaching a Classifier to Reject Unknown Images

Course project by Zhiyang Wang, Yinfan Chen and Ziyang Xu. The final experiment adapts Outlier Exposure (OE) to CIFAR-10 and CIFAR-100 ResNet-18 models, jointly trained from random initialization. Each task has a converged CE reference and a single locked OE checkpoint for both OOD benchmarks.

## Final results: compare within each score

主表分为 MSP 与 Energy 两块。仅在同一分数、同一任务内比较 CE 与 OE；Energy置信度=-E=logsumexp(logits)，T=1。AUROC↑、FPR95↓（OOD正类口径）。


### MSP

| ID / model | ID accuracy % | SVHN AUC / FPR95 | DTD AUC / FPR95 |
|---|---:|---:|---:|
| CIFAR10 baseline | 94.57 | 0.9149 / 0.2491 | 0.9029 / 0.3179 |
| CIFAR10 oe | 94.22 | 0.9763 / 0.0621 | 0.9881 / 0.0364 |
| CIFAR100 baseline | 76.69 | 0.8238 / 0.4877 | 0.7802 / 0.6008 |
| CIFAR100 oe | 75.66 | 0.9413 / 0.2359 | 0.8822 / 0.4525 |

### ENERGY

| ID / model | ID accuracy % | SVHN AUC / FPR95 | DTD AUC / FPR95 |
|---|---:|---:|---:|
| CIFAR10 baseline | 94.57 | 0.9163 / 0.3151 | 0.9067 / 0.4414 |
| CIFAR10 oe | 94.22 | 0.9774 / 0.0581 | 0.9879 / 0.0363 |
| CIFAR100 baseline | 76.69 | 0.8617 / 0.4289 | 0.7876 / 0.6213 |
| CIFAR100 oe | 75.66 | 0.9527 / 0.1883 | 0.8948 / 0.3997 |

FPR95 here follows OE Section 4.1: OOD-positive, ID false alarms at approximately 95% OOD recall. It differs from the old ID-recall95 convention; both definitions are retained in the raw evidence. ID accuracy decreases by **0.35 / 1.03 percentage points**. This is a one-seed, exploratory benchmark study with a different backbone/data setup from the original paper.

## Final report and presentation

See [the two-page report](reports/final/Final_Report_OE.pdf), [English slides with real LaTeX table crops](reports/final/Final_Presentation_OE.pptx), [five-minute English script](reports/final/5分钟英文讲稿.md), and [Chinese Q&A](reports/final/答辩问答.md). The Nature-inspired, editable six main slides cover the full project, accept/reject demo, separate MSP/Energy table blocks, MSP distributions, ID UMAP, difficulties, solutions and lessons; three extra slides are question backups. Materials are generated locally under `deliverables/oe_final` and published under `reports/final`.

The canonical report is compiled from [editable LaTeX](reports/final/latex/main.tex), including [booktabs tables](reports/final/latex/tables/main_results.tex). Upload the entire `latex` folder to Overleaf and choose pdfLaTeX. A [separate supplement](reports/final/Supplement_OE.pdf) records validation weights, image-bootstrap intervals and the course-requirement check. These checks do not replace multiple training seeds. Energy histograms are currently omitted from the report, slides and release archive; the main table still includes Energy.

## Reproduce or check

[README_OE_FINAL.md](README_OE_FINAL.md) gives exact training and artifact commands, data sources, splits and selection rules. A quick CPU-only check needs no datasets or weights:

```bash
pip install -r requirements-check.txt
python -m src.oe_verify_scores
```

For training, install `requirements-final.txt`, run `python -m src.oe_fetch_data` to download the exact parquet formats and auxiliary pool (immutable revisions and SHA256 checks). Then run `src.oe_revision_prepare`, then `src.oe_scratch` as documented. Final weights are 0.5 for C10 and 0.02 for C100; all start with OE in the first batch and run through the convergence check. Selection uses ID development accuracy and held-out auxiliary MSP AUROC, with no per-OOD-test model choice. Dataset pixels, large checkpoints and the original paper PDF are omitted from GitHub. The single complete local archive `deliverables/final_oe_complete.zip` includes selected weights and raw logits.

## Earlier stages and references

The submitted third report remains [reports/pre3/progress_report3_final.pdf](reports/pre3/progress_report3_final.pdf), with [third-stage documentation](README_PRE3.md). The [starter README](README_STARTER.md) describes earlier data setup; its short training commands are historical, not the final protocol.

- [OE paper](https://arxiv.org/abs/1812.04606), especially Appendix C for joint training from scratch.
- [Official OE implementation](https://github.com/hendrycks/outlier-exposure).

The final study reproduces the core OE idea, not the paper's original architecture or exact numerical results. Logs include unsuccessful weight settings. Tests and independent score checks cover the OE loss, augmentation, convergence rules, and the two FPR95 definitions.

All displayed PowerPoint tables are genuine pdfLaTeX table crops, not generated illustrations. Their editable `.tex`, cropped vector PDF and high-resolution PNG are included. Energy is evaluated on the same locked models; model selection still used auxiliary-validation MSP, unchanged from the recorded protocol.
