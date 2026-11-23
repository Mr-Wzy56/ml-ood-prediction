"""Shared, explicit data and metric protocol for the third milestone."""
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from src.data import transforms_for, MEAN, STD, read_excluded_classes
from src.model import make_model
from src.metrics import detection_metrics, ece

ROOT = Path('runs/pre3')


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def loader(ds, batch_size=128, shuffle=False, seed=42, workers=4, drop_last=False):
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      pin_memory=True, generator=gen, drop_last=drop_last,
                      persistent_workers=workers > 0)


def prepare_split(task):
    path = ROOT / 'splits' / f'{task}.json'
    if path.exists():
        return json.loads(path.read_text())
    perm = torch.randperm(50000, generator=torch.Generator().manual_seed(42)).tolist()
    cls = datasets.ImageFolder('data/tiny-imagenet-200/train')
    exclusion = Path(f'data/tinyimagenet_exclude_{task}.txt')
    excluded = read_excluded_classes(exclusion)
    if excluded - set(cls.classes):
        raise ValueError('Unknown exclusion class')
    kept = sorted(set(cls.classes) - excluded)
    idx = np.random.default_rng(2026).permutation(len(kept))
    val_classes = sorted(kept[i] for i in idx[:int(len(kept) * .2)])
    train_classes = sorted(set(kept) - set(val_classes))
    split = {'id_dataset': task, 'split_seed': 42, 'aux_split_seed': 2026,
             'id_train': perm[5000:], 'id_dev': perm[:3000], 'id_cal': perm[3000:5000],
             'aux_train_classes': train_classes, 'aux_val_classes': val_classes,
             'exclusion_sha256': sha256(exclusion),
             'notes': 'ID development/calibration were both used as validation in Pre2. Old energy models saw all kept Tiny ImageNet classes; their aux metrics cannot be used for model selection.'}
    write_json(path, split)
    return split


def id_data(task, train_seed=42):
    split = prepare_split(task)
    cls = {'cifar10': datasets.CIFAR10, 'cifar100': datasets.CIFAR100}[task]
    base = cls(root='data', train=True, download=False, transform=transforms_for(False))
    aug = cls(root='data', train=True, download=False, transform=transforms_for(True))
    return {
        'train': loader(Subset(aug, split['id_train']), shuffle=True, seed=train_seed),
        'train_plain': loader(Subset(base, split['id_train']), batch_size=256),
        'dev': loader(Subset(base, split['id_dev']), batch_size=256),
        'cal': loader(Subset(base, split['id_cal']), batch_size=256),
    }


def aux_data(task, train_seed=42):
    split = prepare_split(task)
    ds = datasets.ImageFolder('data/tiny-imagenet-200/train', transform=transforms.Compose([
        transforms.Resize((32, 32)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)]))
    groups = {}
    for role, key in [('train', 'aux_train_classes'), ('val', 'aux_val_classes')]:
        classes = set(split[key])
        ids = [i for i, (_, c) in enumerate(ds.samples) if ds.classes[c] in classes]
        groups[role] = loader(Subset(ds, ids), batch_size=128 if role == 'train' else 256,
                              shuffle=role == 'train', seed=train_seed + 100,
                              drop_last=role == 'train')
    return groups


def load_model(path, device='cuda'):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    model = make_model(10 if ck['id_dataset'] == 'cifar10' else 100).to(device)
    model.load_state_dict(ck['model'])
    return model, ck


@torch.no_grad()
def collect(model, data, device='cuda'):
    model.eval()
    logits, labels = [], []
    for x, y in data:
        logits.append(model(x.to(device, non_blocking=True)).cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(logits), np.concatenate(labels)


def score(logits, method):
    z = torch.as_tensor(logits, dtype=torch.float64)
    if method == 'msp':
        return F.softmax(z, dim=1).max(1).values.numpy()
    if method == 'energy':
        return torch.logsumexp(z, dim=1).numpy()
    raise ValueError(method)


def risk_curve(scores, correct):
    """Full finite-sample curve; tied scores use stable original sample order."""
    scores, correct = np.asarray(scores), np.asarray(correct, dtype=bool)
    if len(scores) == 0 or len(scores) != len(correct):
        raise ValueError('Nonempty aligned scores and correctness are required')
    order = np.argsort(-scores, kind='stable')
    k = np.arange(1, len(scores) + 1)
    return k / len(scores), np.cumsum(~correct[order]) / k


def id_metrics(logits, labels):
    z = torch.as_tensor(logits, dtype=torch.float64)
    probs = z.softmax(1).numpy()
    correct = logits.argmax(1) == labels
    out = {'accuracy': float(correct.mean()), 'ece': ece(probs, labels),
           'nll': float(F.cross_entropy(z, torch.as_tensor(labels, dtype=torch.long)))}
    for method in ['msp', 'energy']:
        cov, risk = risk_curve(score(logits, method), correct)
        out[method] = {'aurc': float(risk.mean()), **{
            f'risk{int(c * 100)}': float(risk[int(np.ceil(c * len(risk))) - 1])
            for c in [.8, .9, .95]}}
    return out


def dev_metrics(model, dev_loader, aux_loader=None):
    z, y = collect(model, dev_loader)
    out = id_metrics(z, y)
    if aux_loader is not None:
        oz, _ = collect(model, aux_loader)
        for method in ['msp', 'energy']:
            out[method]['aux_ood'] = detection_metrics(score(z, method), score(oz, method))
        out['aux_energy_quantiles'] = np.quantile(-score(oz, 'energy'), [.05, .5, .95]).tolist()
    out['id_energy_quantiles'] = np.quantile(-score(z, 'energy'), [.05, .5, .95]).tolist()
    return out


@torch.no_grad()
def recalibrate_bn(model, train_loader):
    """Reestimate BN on ID train only. Parameters remain bit-identical."""
    before = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}
    model.eval()
    bn = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    momenta = [m.momentum for m in bn]
    for m in bn:
        m.reset_running_stats()
        m.momentum = None
        m.train()
    for x, _ in train_loader:
        model(x.cuda(non_blocking=True))
    for m, momentum in zip(bn, momenta):
        m.momentum = momentum
    model.eval()
    assert all(torch.equal(before[n], p.detach().cpu()) for n, p in model.named_parameters())
