"""OOD-prioritized selection following user steering, before any final tests."""
import json
from datetime import datetime, timezone
import torch
from src.pre3_common import ROOT, seed_all, write_json, sha256, id_data, aux_data, load_model, dev_metrics
from src.pre3_train import VARIANTS


def main():
    seed_all()
    if (ROOT/'evaluation_summary.json').exists():
        print('Final evaluation already exists; keeping the existing selection lock.')
        return
    original_lock=ROOT/'selection_lock.json'
    if original_lock.exists() and not (ROOT/'initial_id_guard_selection.json').exists():
        write_json(ROOT/'initial_id_guard_selection.json',json.loads(original_lock.read_text()))
    protocol=ROOT/'protocol_ood.json'
    if not protocol.exists():
        write_json(protocol, {'reason': 'User clarified before final testing: prioritize OOD detection; classification and selective prediction are secondary.', 'checkpoint_rule': 'Use final epoch 5 for every new variant; epoch selection no longer depends on ID accuracy. Train candidates are unchanged.', 'candidate_scores': ['msp', 'energy'], 'primary': 'Maximize ID-development vs auxiliary-heldout-class AUROC (ID-positive).', 'secondary': 'On an exact AUROC tie, minimize auxiliary FPR95, then fixed lexical model and score order.', 'accuracy': 'Report as secondary; flag a development drop greater than 2 percentage points vs original Standard. This flag does not silently remove OOD results.', 'reporting': 'Report both scores for every candidate; choose a single model and score per ID task before viewing test results. Test SVHN/DTD cannot select scores separately.', 'calibration': 'Same ID-only temperature fitting; calibrated ECE/NLL are auxiliary results.'})
    selected, scores, hashes, details, baselines = {}, {}, {}, {}, {}
    for task in ['cifar10','cifar100']:
        data,aux=id_data(task),aux_data(task)
        model,_=load_model(f'runs/{task}-baseline/best.pt')
        base=dev_metrics(model,data['dev'],aux['val'])
        baselines[task]=base
        del model,data,aux
        candidates=[];hashes[task]={};details[task]={}
        for variant in VARIANTS:
            name=variant['name']; folder=ROOT/f'{task}-{name}'
            completed=json.loads((folder/'completed.json').read_text())
            history=json.loads((folder/'history.json').read_text())['history']
            final=history[-1]
            assert final['epoch']==5
            ck=torch.load(folder/'last.pt',map_location='cpu',weights_only=False)
            assert ck['epoch']==5
            # A separate file preserves the earlier provisional best checkpoint.
            final_ck={k:v for k,v in ck.items() if k not in ['optimizer','scheduler','torch_rng','cuda_rng']}
            final_ck['selection_rule']='fixed final epoch; OOD-prioritized selection'
            torch.save(final_ck,folder/'ood_final.pt')
            hashes[task][name]=sha256(folder/'ood_final.pt')
            dev=final['dev']
            details[task][name]=dict(epoch=5,dev=dev,
                accuracy_drop_flag=dev['accuracy'] < base['accuracy']-.02)
            for method in ['msp','energy']:
                m=dev[method]['aux_ood']
                candidates.append((m['auroc_id_positive'],-m['fpr95_ood'],name,method))
        best=sorted(candidates,key=lambda x:(-x[0],-x[1],x[2],x[3]))[0]
        selected[task],scores[task]=best[2],best[3]
    lock=dict(locked_utc=datetime.now(timezone.utc).isoformat(),selected=selected,selected_scores=scores,
              protocol_sha256=sha256(ROOT/'protocol.json'),ood_protocol_sha256=sha256(protocol),
              checkpoint_filename='ood_final.pt',checkpoints=hashes,development=details,
              baseline_development=baselines,
              note='User requested OOD priority before final testing. All candidates use fixed epoch 5; model and score selected only by auxiliary validation AUROC, FPR95 tie break. Classification is secondary.')
    write_json(original_lock,lock)
    print(json.dumps(lock,indent=2),flush=True)

if __name__=='__main__':main()
