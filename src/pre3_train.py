"""Small, predeclared Pre3 experiment suite. No test data are loaded here."""
import argparse
import json
import platform
import time
from datetime import datetime, timezone
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from src.pre3_common import (ROOT, write_json, sha256, seed_all, id_data, aux_data,
                              load_model, dev_metrics, prepare_split)

VARIANTS = [
    dict(name='ce_control', method='ce', bn='frozen', weight=0.),
    dict(name='energy_sequential', method='energy', bn='sequential', weight=.005),
    dict(name='energy_frozen', method='energy', bn='frozen', weight=.005),
    dict(name='oe_w010', method='oe', bn='frozen', weight=.1),
    dict(name='oe_w050', method='oe', bn='frozen', weight=.5),
]


def train_epoch(model, data, aux, opt, config):
    model.train()
    if config['bn'] == 'frozen':
        for m in model.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                m.eval()  # affine weights still learn; only running statistics freeze
    it = iter(aux) if config['method'] != 'ce' else None
    totals = dict(ce=0., auxiliary=0., energy_in=0., energy_out=0., loss=0., correct=0., n=0)
    for x, y in data:
        x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
        z = model(x)
        ce = F.cross_entropy(z, y)
        aloss = z.new_zeros(())
        einloss = z.new_zeros(())
        eoutloss = z.new_zeros(())
        if it is not None:
            try:
                ox, _ = next(it)
            except StopIteration:
                it = iter(aux)
                ox, _ = next(it)
            oz = model(ox.cuda(non_blocking=True))
            if config['method'] == 'energy':
                ein, eout = -z.logsumexp(1), -oz.logsumexp(1)
                einloss = F.relu(ein - config['in_margin']).square().mean()
                eoutloss = F.relu(config['out_margin'] - eout).square().mean()
                aloss = einloss + eoutloss
            else:
                aloss = -F.log_softmax(oz, 1).mean(1).mean()
        loss = ce + config['weight'] * aloss
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite training loss')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        n = len(y)
        for key, val in [('ce', ce), ('auxiliary', aloss), ('energy_in', einloss),
                         ('energy_out', eoutloss), ('loss', loss)]:
            totals[key] += float(val.detach()) * n
        totals['correct'] += int((z.argmax(1) == y).sum())
        totals['n'] += n
    n = totals.pop('n')
    return {k: v / n for k, v in totals.items()}


def train_one(task, variant, gate=None):
    name = variant['name']
    out = ROOT / f'{task}-{name}'
    if (out / 'completed.json').exists():
        return json.loads((out / 'completed.json').read_text())
    if (out / 'history.json').exists():
        raise RuntimeError(f'Incomplete run exists: {out}. Resume explicitly; never overwrite evidence.')
    seed_all(42)
    data, aux = id_data(task), aux_data(task)
    source = f'runs/{task}-baseline/best.pt'
    model, _ = load_model(source)
    config = dict(**variant, id_dataset=task, train_seed=42, split_seed=42, epochs=5,
                  lr=.001, momentum=.9, weight_decay=5e-4, batch_size=128,
                  in_margin=-5., out_margin=-1., source=source, source_sha256=sha256(source),
                  split_file=str(ROOT / 'splits' / f'{task}.json'),
                  split_sha256=sha256(ROOT / 'splits' / f'{task}.json'),
                  gate=gate, bn_affine_trainable=True, auxiliary_augmentation='resize_only')
    out.mkdir(exist_ok=True)
    write_json(out / 'config.json', config)
    opt = torch.optim.SGD(model.parameters(), lr=.001, momentum=.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 5)
    history, saved_key, saved_row = [], None, None
    start = time.time()
    for epoch in range(1, 6):
        epstart = time.time()
        lr = opt.param_groups[0]['lr']
        train = train_epoch(model, data['train'], aux['train'], opt, config)
        dev = dev_metrics(model, data['dev'], aux['val'])
        eligible = gate is None or (dev['accuracy'] >= gate['min_accuracy'] and
                                   dev['msp']['aurc'] <= gate['max_aurc'])
        # Eligible candidates outrank all ineligible candidates. If none qualifies,
        # keep the best-accuracy failed candidate for transparent reporting.
        if gate is None:
            key = (dev['accuracy'], -dev['nll'])
        elif eligible:
            key = (1, dev['msp']['aux_ood']['auroc_id_positive'], -dev['msp']['aurc'])
        else:
            key = (0, dev['accuracy'], -dev['msp']['aurc'])
        sched.step()
        row = dict(epoch=epoch, lr=lr, train=train, dev=dev, eligible=eligible,
                   seconds=time.time() - epstart)
        history.append(row)
        ck = dict(model=model.state_dict(), epoch=epoch, seed=42, split_seed=42,
                  id_dataset=task, pre3_config=config, dev=dev)
        if saved_key is None or key > saved_key:
            saved_key, saved_row = key, row
            torch.save(ck, out / 'best.pt')
        torch.save({**ck, 'optimizer': opt.state_dict(), 'scheduler': sched.state_dict(),
                    'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all()}, out / 'last.pt')
        write_json(out / 'history.json', dict(config=config, history=history))
        print(json.dumps(dict(task=task, variant=name, epoch=epoch, train_loss=train['loss'],
                              accuracy=dev['accuracy'], aurc=dev['msp']['aurc'],
                              aux_auroc=dev['msp']['aux_ood']['auroc_id_positive'],
                              eligible=eligible, seconds=row['seconds'])), flush=True)
    result = dict(config=config, selected=saved_row, seconds=time.time() - start,
                  checkpoint_sha256=sha256(out / 'best.pt'))
    write_json(out / 'completed.json', result)
    del model, data, aux
    torch.cuda.empty_cache()
    return result


def main():
    if (ROOT / 'evaluation_summary.json').exists():
        print('Final evaluation already exists; keeping the frozen training and selection artifacts.')
        return
    seed_all()
    protocol_path = ROOT / 'protocol.json'
    if not protocol_path.exists():
        for task in ['cifar10', 'cifar100']:
            prepare_split(task)
        write_json(protocol_path, dict(
            created_utc=datetime.now(timezone.utc).isoformat(), stage='Pre3, exploratory single training seed',
            variants=VARIANTS, epochs=5, lr=.001, split_seed=42, train_seed=42,
            id_split='45000 train / 3000 development / 2000 calibration; same original 5000 holdout as Pre2',
            aux_split='20% of retained Tiny ImageNet classes held out; split seed 2026',
            selection='CE: highest ID development accuracy, NLL tie break. Others: accuracy >= CE-0.005 and MSP AURC <= CE*1.05; maximize auxiliary-validation MSP AUROC. If no candidate passes, retain best-accuracy candidate but mark failed.',
            primary_score='MSP for model selection and selective prediction; report both MSP and Energy OOD results for every model.',
            final_evaluation='Only after writing selection_lock.json; no subsequent test-driven tuning.',
            limitations=['SVHN/DTD and whole ID validation were observed during Pre2.',
                         'Old FT checkpoints saw all auxiliary classes: auxiliary holdout is not independent for them.',
                         'Single seed: no statistical-significance claims.',
                         'Only 5 added epochs; stronger baseline and multi-seed runs reserved for Pre4.']
        ))
    environment = dict(python=platform.python_version(), torch=torch.__version__,
                       torchvision=torchvision.__version__, cuda=torch.version.cuda,
                       gpu=torch.cuda.get_device_name(), threads=torch.get_num_threads(),
                       cudnn_deterministic=torch.backends.cudnn.deterministic)
    write_json(ROOT / 'environment.json', environment)
    completed = {}
    for task in ['cifar10', 'cifar100']:
        completed[task] = {}
        ce = train_one(task, VARIANTS[0])
        completed[task]['ce_control'] = ce
        dev = ce['selected']['dev']
        gate = dict(min_accuracy=dev['accuracy'] - .005, max_aurc=dev['msp']['aurc'] * 1.05)
        for variant in VARIANTS[1:]:
            completed[task][variant['name']] = train_one(task, variant, gate)
        write_json(ROOT / 'training_summary.json', completed)
    selected = {}
    for task, variants in completed.items():
        pool = [(n, r) for n, r in variants.items()
                if n != 'ce_control' and r['selected']['eligible']]
        selected[task] = max(pool, key=lambda v: v[1]['selected']['dev']['msp']['aux_ood']['auroc_id_positive'])[0] if pool else 'ce_control'
    lock = dict(locked_utc=datetime.now(timezone.utc).isoformat(), selected=selected,
                protocol_sha256=sha256(protocol_path),
                checkpoints={task: {name: r['checkpoint_sha256'] for name, r in variants.items()}
                             for task, variants in completed.items()},
                note='Selection depends only on ID development and held-out auxiliary classes. All variants will be reported, including failed gates.')
    write_json(ROOT / 'selection_lock.json', lock)
    print('SELECTION LOCKED', json.dumps(lock), flush=True)

if __name__ == '__main__':
    main()
