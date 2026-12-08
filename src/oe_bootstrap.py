"""Paired, stratified image bootstrap for frozen models; no training or selection.

Intervals quantify test-image sampling only, conditional on one trained seed.
The fixed-score ranking is reused to avoid sorting on every bootstrap draw.
"""
import argparse,json,hashlib,time
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

def ranked_auc(id_scores,ood_scores):
    ids=np.asarray(id_scores);ood=np.asarray(ood_scores)
    levels,inverse=np.unique(np.r_[ids,ood],return_inverse=True)
    ii,oi=inverse[:len(ids)],inverse[len(ids):];size=len(levels)
    def calculate(wi,wo):
        p=np.bincount(ii,weights=wi,minlength=size)
        n=np.bincount(oi,weights=wo,minlength=size)
        return float(np.dot(p,np.cumsum(n)-.5*n)/(wi.sum()*wo.sum()))
    return calculate

def main():
    p=argparse.ArgumentParser();p.add_argument('--draws',type=int,default=1000);a=p.parse_args()
    assert a.draws>=100
    d=Path('deliverables/oe_final');folder=d/'evidence/scores'
    if not folder.exists():folder=Path('reports/final/evidence/scores')
    out=d/'evidence';out.mkdir(parents=True,exist_ok=True)
    protocol=dict(method='paired stratified percentile bootstrap; resample ID and OOD separately, sharing indices between CE/OE',draws=a.draws,seed=20261208,confidence=.95,selection='frozen; no new checkpoint or hyperparameter selection',scope='conditional test-image sampling uncertainty only; NOT training-seed variance or external-domain generalization',sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.glob('*.npz')})
    (out/'bootstrap_protocol.json').write_text(json.dumps(protocol,indent=2))
    rng=np.random.default_rng(protocol['seed']);results=[];accs=[];start=time.time()
    for task in ['cifar10','cifar100']:
        b=np.load(folder/f'{task}-baseline.npz');o=np.load(folder/f'{task}-oe.npz')
        np.testing.assert_array_equal(b['id_labels'],o['id_labels']);ni=len(b['id_msp'])
        diff=o['id_correct'].astype(float)-b['id_correct'].astype(float)
        ac=np.array([diff[rng.integers(ni,size=ni)].mean() for _ in range(a.draws)])
        accs.append(dict(task=task,change_pp=float(diff.mean()*100),ci95_pp=(np.quantile(ac,[.025,.975])*100).tolist()))
        for dataset in ['svhn','dtd']:
            no=len(b[dataset+'_msp']);fb=ranked_auc(b['id_msp'],b[dataset+'_msp']);fo=ranked_auc(o['id_msp'],o[dataset+'_msp']);ones_i=np.ones(ni);ones_o=np.ones(no)
            y=np.r_[np.ones(ni),np.zeros(no)]
            for arr,f in [(b,fb),(o,fo)]:assert abs(f(ones_i,ones_o)-roc_auc_score(y,np.r_[arr['id_msp'],arr[dataset+'_msp']]))<1e-12
            estimates=[]
            for _ in range(a.draws):
                wi=np.bincount(rng.integers(ni,size=ni),minlength=ni);wo=np.bincount(rng.integers(no,size=no),minlength=no)
                estimates.append(fo(wi,wo)-fb(wi,wo))
            results.append(dict(task=task,ood=dataset,baseline_auroc=fb(ones_i,ones_o),oe_auroc=fo(ones_i,ones_o),change=fo(ones_i,ones_o)-fb(ones_i,ones_o),ci95=np.quantile(estimates,[.025,.975]).tolist()))
            print(json.dumps(results[-1]),flush=True)
    report=dict(protocol=protocol,auroc=results,id_accuracy=accs,seconds=time.time()-start)
    (out/'bootstrap_results.json').write_text(json.dumps(report,indent=2));print('Saved frozen-model sampling check',flush=True)
if __name__=='__main__':main()
