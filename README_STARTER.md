# OOD Detection and Selective Prediction

> **Pre3 progress:** See [README_PRE3.md](README_PRE3.md) for the corrected exclusion parser, controlled experiments, evaluation protocol, and report artifacts. The starter text below describes the earlier implementation.

Starter implementation for the project described in the first presentation. It supports two separate known-class tasks (CIFAR-10 and CIFAR-100), a ResNet-18 baseline and energy-aware fine-tuning with filtered Tiny ImageNet images, followed by untouched SVHN and DTD OOD evaluation.

## Scope to confirm

The first presentation specifies **both CIFAR-10 and CIFAR-100 as separate ID benchmarks**, Tiny ImageNet as auxiliary training data, and SVHN plus DTD as final OOD test sets. This is more specific than the original written proposal, which described CIFAR-100 as OOD, listed CIFAR-10-C, and mentioned optional Outlier Exposure. The implementation now follows the first presentation. Confirm the final scope with the instructor/group and keep the slides, milestone report, and experiments consistent. CIFAR-10-C remains an optional robustness extension and is not one of the four primary OOD comparisons.

## Setup (AutoDL/Linux)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Install a PyTorch build compatible with the AutoDL CUDA image if needed. Check GPU availability with `python -c "import torch; print(torch.cuda.is_available())"`.

## Data protocol

- CIFAR-10 and CIFAR-100 are downloaded into `data/`. Each is trained as its **own classifier** with independent train/validation/test splits. Validation comes from the original training partition; official test data remain held out.
- Put the extracted Tiny ImageNet training images under `data/tiny-imagenet-200/train/<wnid>/...`. Edit `data/tinyimagenet_exclude.txt` to list class IDs/names to exclude, one per line. Build and document the exclusion list before training; the starter cannot infer semantic category overlap automatically.
- SVHN and DTD are used only as final OOD tests. Do not use their scores to select thresholds or tune models.
- CIFAR-10-C is optional; its `.npy` corruption arrays and `labels.npy` can be used with the dedicated evaluator.

To download all five core datasets and create a portable ZIP on AutoDL, install project requirements and run:

```bash
python -m src.download_datasets --root data --bundle datasets_bundle.zip
```

This downloads CIFAR-10/100, SVHN, DTD and Tiny ImageNet, then creates the ZIP with paths rooted at `data/`. It may take time and several GB of disk space after extraction. To use the bundle on another machine, unzip it at the project root.

## Run

Train each baseline:

```bash
python -m src.train --id-dataset cifar10 --output runs/cifar10-baseline --epochs 20
python -m src.train --id-dataset cifar100 --output runs/cifar100-baseline --epochs 20
```

Train energy-aware variants (first complete and verify baseline runs):

```bash
python -m src.train --id-dataset cifar10 --energy-aware --aux-root data/tiny-imagenet-200/train --output runs/cifar10-energy --epochs 20
python -m src.train --id-dataset cifar100 --energy-aware --aux-root data/tiny-imagenet-200/train --output runs/cifar100-energy --epochs 20
```

Evaluate the 2 × 2 comparisons (two methods for each checkpoint):

```bash
python -m src.evaluate --checkpoint runs/cifar10-baseline/best.pt --method msp --output runs/cifar10-baseline-msp
python -m src.evaluate --checkpoint runs/cifar10-baseline/best.pt --method energy --output runs/cifar10-baseline-energy
```

Repeat for each CIFAR-10/CIFAR-100 baseline and energy-aware checkpoint. The evaluator selects the MSP/energy confidence threshold using validation ID scores at the requested coverage (default 95%), then reports ID accuracy, ECE, selective coverage/error, AUROC, AUPR, FPR95 and a risk-coverage CSV. Higher confidence means more ID-like; the energy option uses `T logsumexp(logits/T)` (negative conventional free energy).

Optional CIFAR-10-C example:

```bash
python -m src.evaluate_cifar10c --checkpoint runs/cifar10-baseline/best.pt --npy data/CIFAR-10-C/gaussian_noise.npy --severity 1
```

## Current implementation and limits

The energy-aware branch adds a margin-based energy separation loss to cross-entropy; margins and weight are configurable and must be tuned using training/validation data only. The Tiny ImageNet overlap exclusion is an explicit text list that the team must curate and report. DTD uses the official test split. Keep seeds, configs, package versions, checkpoints and exact data preparation steps with experiment results. No experiments have been run in this starter yet, so report measured results only after AutoDL runs finish.
