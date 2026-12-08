"""Evaluate frozen OE choices and matched controls using both consistently paired scores."""
import json
import numpy as np
from src.oe_metrics import paper_metrics
from pathlib import Path
from torchvision import datasets
from src.pre3_common import seed_all,id_data,loader,write_json,sha256,score
from src.data import transforms_for,ood_loaders
import src.pre3_evaluate as evaluator
R=Path('runs/oe_scratch')
def main():
 seed_all();lock=json.load(open(R/'selection_lock.json'));evaluator.ROOT=R;results={}
 for task in ['cifar10','cifar100']:
  choice=lock['selected'][task];assert sha256(choice['checkpoint'])==choice['sha256'];assert sha256(choice['baseline'])==choice['baseline_sha256']
  cls=datasets.CIFAR10 if task=='cifar10' else datasets.CIFAR100
  data=id_data(task);test=loader(cls('data',train=False,transform=transforms_for(False)),batch_size=256);ood=ood_loaders(batch_size=256)
  results[task]={}
  paths={'baseline':choice['baseline'],'oe':choice['checkpoint']}
  for name,path in paths.items():
   results[task][name]=evaluator.evaluate_one(task,name,path,data['cal'],test,ood)
   raw=np.load(R/'evaluation'/f'{task}-{name}'/'logits.npz')
   for method in ['msp','energy']:
    for dataset in ['svhn','dtd']:
     paper=paper_metrics(score(raw['id_logits'],method),score(raw[dataset+'_logits'],method))
     original=results[task][name]['ood'][dataset][method]
     assert abs(paper['auroc_ood_positive']-original['auroc_id_positive'])<1e-12
     original.update(paper)
   results[task][name]['fpr95_convention']='Main: OOD-positive / ID false alarms at nearest 95% OOD recall, as OE paper; fpr95_ood is legacy ID-recall95 and retained separately.'
   write_json(R/'evaluation'/f'{task}-{name}'/'metrics.json',results[task][name])
   print(task,name,results[task][name]['id_raw']['accuracy'],results[task][name]['ood'],flush=True)
 write_json(R/'evaluation_summary.json',results)
if __name__=='__main__':main()
