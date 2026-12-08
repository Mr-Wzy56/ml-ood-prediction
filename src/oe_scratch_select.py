"""Freeze accuracy-constrained OE selection after ID-only convergence."""
import json,shutil
from datetime import datetime,timezone
from pathlib import Path
from src.pre3_common import write_json,sha256
R=Path('runs/oe_scratch')
def main():
 selected={};details={}
 for task in ['cifar10','cifar100']:
  ce=json.load(open(R/f'{task}-ce/completed.json'));assert ce['convergence']['converged']
  gate=ce['best_dev_accuracy']-.01;pool=[]
  for run in R.glob(task+'-oe_w*'):
   if not (run/'completed.json').exists():continue
   info=json.load(open(run/'completed.json'))
   if not info['convergence']['converged']:continue
   hist=json.load(open(run/'history.json'))
   for row in hist:
    if 'aux_msp' not in row:continue
    eligible=row['dev_accuracy']>=gate
    details[str(run)+':'+str(row['epoch'])]=dict(accuracy=row['dev_accuracy'],aux=row['aux_msp'],eligible=eligible)
    if eligible:
     ck=run/'candidates'/f"epoch_{row['epoch']:03}.pt"
     assert ck.exists();pool.append((row['aux_msp']['auroc_id_positive'],-row['aux_msp']['fpr95_ood'],ck,row,run))
   if info['best_dev_accuracy']>=gate:
    from src.oe_best_id_aux import evaluate
    row=evaluate(task,run)
    if row['dev_accuracy']>=gate:
     details[str(run)+':best_id']=dict(accuracy=row['dev_accuracy'],aux=row['aux_msp'],eligible=True)
     pool.append((row['aux_msp']['auroc_id_positive'],-row['aux_msp']['fpr95_ood'],run/'best_id.pt',row,run))
  fixed_pool_available=bool(pool)
  for path in R.glob(task+'-oe_joint_refine_w*/completed.json'):
   info=json.load(open(path));flat=info['selected'];run=path.parent
   row=dict(epoch=flat['epoch'],dev_accuracy=flat['dev_accuracy'],aux_msp=flat['aux_msp'])
   eligible=row['dev_accuracy']>=gate
   details[str(run)]=dict(accuracy=row['dev_accuracy'],aux=row['aux_msp'],eligible=eligible)
   if eligible and not fixed_pool_available:pool.append((row['aux_msp']['auroc_id_positive'],-row['aux_msp']['fpr95_ood'],run/'selected.pt',row,run))
  if not pool:raise RuntimeError('No converged scratch OE checkpoint passes 1pp gate for '+task)
  best=max(pool,key=lambda x:(x[0],x[3]['dev_accuracy'],-x[3]['epoch']));_,_,ck,row,run=best
  dest=run/'selected.pt'
  if dest.exists():assert sha256(dest)==sha256(ck),'Do not overwrite a frozen selection'
  else:shutil.copy2(ck,dest)
  if (run/'selected.json').exists():shutil.copy2(run/'selected.json',run/'training_selected.json')
  write_json(run/'selected.json',dict(epoch=row['epoch'],dev=dict(accuracy=row['dev_accuracy'],msp=row['aux_msp']),eligible=True,baseline_accuracy=ce['best_dev_accuracy'],gate=gate))
  selected[task]=dict(checkpoint=str(dest),sha256=sha256(dest),score='msp',epoch=row['epoch'],aux_validation_auroc=best[0],baseline=str(R/f'{task}-ce/best_id.pt'),baseline_sha256=sha256(R/f'{task}-ce/best_id.pt'))
 lock=dict(selected=selected,details=details,selection='After convergence: require within 1pp of converged CE dev accuracy. Prefer eligible constant-weight joint-from-scratch models, maximize auxiliary MSP AUROC within this family (higher ID dev accuracy, then earlier epoch tie break). Only use lower-weight joint refinement if no fixed-weight model qualifies. One model and MSP per task.',stage='from-scratch joint OE',caveat='Historical SVHN/DTD are observed benchmarks; exploration is disclosed.')
 path=R/'selection_lock.json'
 if path.exists():
  previous=json.load(open(path));lock['locked_utc']=previous.get('locked_utc');assert previous==lock,'Frozen selection differs'
 else:lock['locked_utc']=datetime.now(timezone.utc).isoformat()
 write_json(path,lock);print(json.dumps(selected,indent=2))
if __name__=='__main__':main()
