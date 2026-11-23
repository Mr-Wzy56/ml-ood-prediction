"""Explain tiny legacy/current baseline differences without changing any model."""
import json
import numpy as np
import torch
from torchvision import datasets
from src.pre3_common import ROOT, seed_all, load_model, loader, collect, score, write_json, sha256
from src.data import transforms_for


def main():
    seed_all()
    torch.backends.cudnn.deterministic=False
    source='runs/cifar100-baseline/best.pt'
    model,_=load_model(source)
    dl=loader(datasets.CIFAR100('data',train=False,download=False,transform=transforms_for(False)),batch_size=128)
    z,y=collect(model,dl)
    # The old scores are useful if present; the original metrics are sufficient
    # to check historical accuracy in the portable reproducibility package.
    old_path='runs/cifar100-baseline-msp/scores.npz'
    from pathlib import Path
    if Path(old_path).exists():
        old=np.load(old_path)['id_test']
        maxdiff=float(abs(score(z,'msp')-old).max())
    else:
        raise FileNotFoundError('Historical score array is required for the numerical audit')
    new=np.load(ROOT/'evaluation/cifar100-pre2_baseline/logits.npz')['id_logits']
    old_metrics=json.loads(Path('runs/cifar100-baseline-msp/metrics.json').read_text())
    result=dict(purpose='Numerical reproducibility audit, no model selection or retraining',
                legacy_batch_size=128,legacy_cudnn_deterministic=False,
                legacy_setting_accuracy=float((z.argmax(1)==y).mean()),
                pre3_batch256_accuracy=float((new.argmax(1)==y).mean()),
                legacy_archive_accuracy=old_metrics['id_test_accuracy'],
                max_msp_diff_to_archive=maxdiff,
                predictions_changed_with_eval_settings=int((z.argmax(1)!=new.argmax(1)).sum()),
                checkpoint_sha256=sha256(source))
    write_json(ROOT/'numerical_audit.json',result)
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
