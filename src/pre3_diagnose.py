"""Development-only diagnosis; never loads official test or OOD test data."""
import time
import torch
from src.pre3_common import *


def main():
    seed_all()
    results = {}
    for task, ft in [('cifar10', 'ft2'), ('cifar100', 'ft4')]:
        data = id_data(task)
        results[task] = {}
        for name, source in [('baseline', f'runs/{task}-baseline/best.pt'),
                             ('pre2_ft', f'runs/{task}-energy-{ft}/best.pt')]:
            model, ck = load_model(source)
            before = dev_metrics(model, data['dev'])
            print(task, name, 'before', before, flush=True)
            started = time.time()
            recalibrate_bn(model, data['train_plain'])
            after = dev_metrics(model, data['dev'])
            print(task, name, 'after', after, flush=True)
            out = ROOT / f'{task}-{name}-bn'
            out.mkdir(exist_ok=True)
            config = {'operation': 'ID-only BN recalibration, no weight update', 'source': source,
                      'source_sha256': sha256(source), 'split_file': str(ROOT / 'splits' / f'{task}.json'),
                      'seconds': time.time() - started, 'parameter_identity_assertion_passed': True}
            torch.save({**ck, 'model': model.state_dict(), 'pre3_config': config}, out / 'best.pt')
            write_json(out / 'config.json', config)
            results[task][name] = {'before': before, 'after': after, **config}
            write_json(ROOT / 'diagnosis.json', results)
        del data
    print('diagnosis complete', flush=True)

if __name__ == '__main__':
    main()
