"""Acceptance: recompute reported metrics and verify provenance without retraining."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from src.pre3_common import ROOT, sha256, id_metrics, score, risk_curve, write_json
from src.metrics import detection_metrics
from src.pre3_evaluate import fit_temperature


def main():
    torch.set_num_threads(4)
    checks=[]
    def check(condition,name):
        if not condition:raise AssertionError(name)
        checks.append(name)
    lock=json.loads((ROOT/'selection_lock.json').read_text())
    check(sha256(ROOT/'protocol.json')==lock['protocol_sha256'],'training protocol hash')
    check(sha256(ROOT/'protocol_ood.json')==lock['ood_protocol_sha256'],'OOD protocol hash')
    for task,variants in lock['checkpoints'].items():
        split=json.loads((ROOT/'splits'/f'{task}.json').read_text())
        tr,de,ca=[set(split[k]) for k in ['id_train','id_dev','id_cal']]
        check(len(tr)==45000 and len(de)==3000 and len(ca)==2000 and not(tr&de or tr&ca or de&ca),task+' ID split')
        check(not(set(split['aux_train_classes'])&set(split['aux_val_classes'])),task+' aux class split')
        base=torch.load(f'runs/{task}-baseline/best.pt',map_location='cpu',weights_only=False)['model']
        candidates=[]
        for name,h in variants.items():
            folder=ROOT/f'{task}-{name}'
            path=folder/lock['checkpoint_filename']
            check(sha256(path)==h,task+' '+name+' checkpoint hash')
            ck=torch.load(path,map_location='cpu',weights_only=False)
            check(ck['epoch']==5,task+' '+name+' fixed final epoch')
            if ck['pre3_config']['bn']=='frozen':
                buffers=[k for k in base if 'running_' in k or 'num_batches_tracked' in k]
                check(all(torch.equal(base[k],ck['model'][k]) for k in buffers),task+' '+name+' BN statistics frozen')
            d=lock['development'][task][name]['dev']
            for method in ['msp','energy']:
                m=d[method]['aux_ood'];candidates.append((m['auroc_id_positive'],-m['fpr95_ood'],name,method))
        best=sorted(candidates,key=lambda x:(-x[0],-x[1],x[2],x[3]))[0]
        check(best[2]==lock['selected'][task] and best[3]==lock['selected_scores'][task],task+' development-only selection reproduced')
    summary=json.loads((ROOT/'evaluation_summary.json').read_text())
    check(len(summary)==14,'all 14 checkpoint evaluations present')
    for r in summary:
        task,name=r['task'],r['model'];tag=task+' '+name
        folder=ROOT/'evaluation'/f'{task}-{name}'
        check(sha256(r['checkpoint'])==r['checkpoint_sha256'],tag+' evaluated checkpoint hash')
        check(r['timestamp_utc']>=lock['locked_utc'],tag+' evaluated after selection lock')
        z=np.load(folder/'logits.npz')
        raw=id_metrics(z['id_logits'],z['id_labels'])
        for key in ['accuracy','ece','nll']:
            check(np.isclose(raw[key],r['id_raw'][key],atol=1e-10),tag+' '+key)
        check(len(z['id_labels'])==10000 and len(z['cal_labels'])==2000,tag+' ID/cal counts')
        cal=fit_temperature(z['cal_logits'],z['cal_labels']);t=cal['temperature']
        check(np.isclose(t,r['calibration']['temperature']),tag+' calibration reproduced')
        check(cal['cal_nll_after']<=cal['cal_nll_before']+1e-8,tag+' calibration NLL optimization')
        scaled=id_metrics(z['id_logits']/t,z['id_labels'])
        check(scaled['accuracy']==raw['accuracy'],tag+' temperature preserves accuracy')
        check(np.isclose(scaled['ece'],r['id_calibrated']['ece']),tag+' calibrated ECE')
        for method in ['msp','energy']:
            ids=score(z['id_logits'],method)
            curve=risk_curve(ids,z['id_correct'])
            check(np.isclose(curve[1].mean(),r['id_raw'][method]['aurc']),tag+' '+method+' AURC')
            threshold=float(np.quantile(score(z['cal_logits'],method),.05))
            check(np.isclose(threshold,r['thresholds'][method]),tag+' '+method+' threshold')
            accepted=ids>=threshold
            check(np.isclose(accepted.mean(),r['selective'][method]['test_coverage']),tag+' '+method+' actual coverage')
            for ood in ['svhn','dtd']:
                os=score(z[f'{ood}_logits'],method);m=detection_metrics(ids,os)
                for key,val in m.items():
                    check(np.isclose(val,r['ood'][ood][method][key],atol=1e-10),tag+' '+method+' '+ood+' '+key)
                check(len(os)==(26032 if ood=='svhn' else 1880),tag+' '+ood+' count')
        if name=='pre2_baseline':
            old=json.loads(Path(f'runs/{task}-baseline-msp/metrics.json').read_text())
            if task=='cifar100':
                audit=json.loads((ROOT/'numerical_audit.json').read_text())
                check(audit['checkpoint_sha256']==r['checkpoint_sha256'],tag+' numerical audit checkpoint identity')
                check(audit['legacy_setting_accuracy']==old['id_test_accuracy'],tag+' historical accuracy reproduced with legacy settings')
                check(abs(raw['accuracy']-old['id_test_accuracy']) <= .0005 and audit['max_msp_diff_to_archive'] < 1e-6,tag+' small documented batch/kernel numerical difference')
            else:
                check(raw['accuracy']==old['id_test_accuracy'],tag+' historical accuracy reproduced exactly')
    out=Path('deliverables/pre3')
    for name in ['Progress_Report3.pdf','Progress_Report3.docx','汇报与答辩材料.docx','第三阶段结果说明.md',
                 'PPT提纲与讲稿.md','老师提问与回答.md','all_results.csv','完整结果表.md']:
        check((out/name).exists() and (out/name).stat().st_size>0,'artifact '+name)
    try:
        from pypdf import PdfReader
    except ImportError:
        sys.path.insert(0,'/tmp/ood-pre3-pdf')
        from pypdf import PdfReader
    check(len(PdfReader(out/'Progress_Report3.pdf').pages)==1,'course report is exactly one PDF page')
    # Code metrics tests are also independently run and retained.
    check('OK' in (ROOT/'logs/tests.log').read_text(),'unit tests passed')
    result=dict(status='PASS',checks_passed=len(checks),checks=checks,
                limitations=['Single training seed; no confidence interval claim.',
                             'Historical ID holdout and OOD benchmarks were previously observed.',
                             'Classification/selective-risk costs are reported, not hidden.'])
    write_json(ROOT/'acceptance.json',result)
    write_json(out/'acceptance.json',result)
    print('PASS',len(checks),'acceptance checks')

if __name__=='__main__':main()
