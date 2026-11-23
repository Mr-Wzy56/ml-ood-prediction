"""Frozen-protocol evaluation and calibration; run only after selection_lock.json."""
import json
import time
from datetime import datetime, timezone
import numpy as np
from scipy.optimize import minimize_scalar
import torch
import torch.nn.functional as F
from torchvision import datasets
from src.data import transforms_for, ood_loaders
from src.metrics import detection_metrics
from src.pre3_common import (ROOT, seed_all, write_json, sha256, load_model, id_data,
                              loader, collect, score, id_metrics, risk_curve)


def fit_temperature(logits, labels):
    z = torch.as_tensor(logits, dtype=torch.float64)
    y = torch.as_tensor(labels, dtype=torch.long)
    def objective(log_t):
        return float(F.cross_entropy(z / np.exp(log_t), y))
    bounds = (np.log(.05), np.log(10.))
    opt = minimize_scalar(objective, bounds=bounds, method='bounded', options={'xatol': 1e-7})
    if not opt.success:
        raise RuntimeError('Temperature optimization failed')
    return dict(temperature=float(np.exp(opt.x)), cal_nll_before=objective(0.),
                cal_nll_after=float(opt.fun), bounds=[.05, 10.],
                boundary_hit=bool(abs(opt.x-bounds[0]) < .001 or abs(opt.x-bounds[1]) < .001))


def evaluate_one(task, name, source, idcal, test, ood):
    out = ROOT / 'evaluation' / f'{task}-{name}'
    out.mkdir(parents=True, exist_ok=True)
    source_hash = sha256(source)
    if (out / 'metrics.json').exists():
        prior = json.loads((out / 'metrics.json').read_text())
        if prior['checkpoint_sha256'] != source_hash:
            raise RuntimeError('Changed checkpoint after evaluation')
        return prior
    start = time.time()
    model, ck = load_model(source)
    cz, cy = collect(model, idcal)
    calibration = fit_temperature(cz, cy)
    calibration['fit_data'] = '2000 original ID validation samples; no test labels used'
    write_json(out / 'calibration.json', calibration)
    z, y = collect(model, test)
    raw = id_metrics(z, y)
    t = calibration['temperature']
    calibrated = id_metrics(z / t, y)
    assert raw['accuracy'] == calibrated['accuracy']
    result = dict(task=task, model=name, checkpoint=str(source), checkpoint_sha256=source_hash,
                  checkpoint_epoch=ck.get('epoch'), id_raw=raw, id_calibrated=calibrated,
                  calibration=calibration, ood={}, thresholds={}, selective={},
                  timestamp_utc=datetime.now(timezone.utc).isoformat(),
                  score_temperature=1., primary_results='raw logits; calibration shown separately')
    correct = z.argmax(1) == y
    arrays = dict(cal_logits=cz, cal_labels=cy, id_logits=z, id_labels=y,
                  id_correct=correct, id_sample_index=np.arange(len(y)))
    for method in ['msp', 'energy']:
        cs, ids = score(cz, method), score(z, method)
        threshold = float(np.quantile(cs, .05))
        accepted = ids >= threshold
        result['thresholds'][method] = threshold
        result['selective'][method] = dict(target_cal_coverage=.95, actual_cal_coverage=float((cs >= threshold).mean()),
                                           test_coverage=float(accepted.mean()),
                                           test_error=float((~correct[accepted]).mean()) if accepted.any() else None)
        coverage, risk = risk_curve(ids, correct)
        np.savetxt(out / f'risk_coverage_{method}.csv', np.column_stack((coverage, risk)),
                   delimiter=',', header='coverage,risk', comments='')
    for ood_name, dl in ood.items():
        oz, oy = collect(model, dl)
        arrays[f'{ood_name}_logits'], arrays[f'{ood_name}_labels'] = oz, oy
        result['ood'][ood_name] = {}
        for method in ['msp', 'energy']:
            ids, os = score(z, method), score(oz, method)
            metrics = detection_metrics(ids, os)
            metrics['ood_acceptance_at_cal_threshold'] = float((os >= result['thresholds'][method]).mean())
            metrics['n_id'], metrics['n_ood'] = len(ids), len(os)
            result['ood'][ood_name][method] = metrics
    np.savez_compressed(out / 'logits.npz', **arrays)
    result['seconds'] = time.time() - start
    write_json(out / 'metrics.json', result)
    print(json.dumps(dict(task=task, model=name, accuracy=raw['accuracy'], ece=raw['ece'],
                          calibrated_ece=calibrated['ece'], aurc=raw['msp']['aurc'],
                          svhn=result['ood']['svhn']['msp'], dtd=result['ood']['dtd']['msp'],
                          seconds=result['seconds'])), flush=True)
    del model
    return result


def main():
    seed_all()
    lock = json.loads((ROOT / 'selection_lock.json').read_text())
    if sha256(ROOT / 'protocol_ood.json') != lock['ood_protocol_sha256']:
        raise RuntimeError('OOD protocol changed after selection')
    filename = lock['checkpoint_filename']
    if sha256(ROOT / 'protocol.json') != lock['protocol_sha256']:
        raise RuntimeError('Protocol changed after selection')
    # Verify every new checkpoint before touching any test loader.
    for task, variants in lock['checkpoints'].items():
        for name, expected in variants.items():
            if sha256(ROOT / f'{task}-{name}' / filename) != expected:
                raise RuntimeError('Checkpoint changed after selection')
    all_results = []
    ood = ood_loaders(batch_size=256)
    for task, ft in [('cifar10', 'ft2'), ('cifar100', 'ft4')]:
        data = id_data(task)
        cls = datasets.CIFAR10 if task == 'cifar10' else datasets.CIFAR100
        test = loader(cls('data', train=False, download=False, transform=transforms_for(False)), batch_size=256)
        sources = {'pre2_baseline': f'runs/{task}-baseline/best.pt',
                   'pre2_ft': f'runs/{task}-energy-{ft}/best.pt',
                   **{name: str(ROOT / f'{task}-{name}' / filename) for name in lock['checkpoints'][task]}}
        for name, source in sources.items():
            all_results.append(evaluate_one(task, name, source, data['cal'], test, ood))
            write_json(ROOT / 'evaluation_summary.json', all_results)
        del data, test
    print('EVALUATION COMPLETE', flush=True)

if __name__ == '__main__':
    main()
