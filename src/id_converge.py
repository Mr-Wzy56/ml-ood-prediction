"""Train ID-only baselines to a measured low-learning-rate plateau before OE."""
import argparse,json,math,time,random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from src.model import make_model
from src.pre3_common import seed_all,id_data,collect,write_json,sha256
R=Path('runs/id_converged')

def plateau(history,anneal,tail_min):
 if len(history)<anneal+tail_min:return dict(converged=False,reason='Annealing or minimum low-LR verification not finished')
 a,b=history[-20:-10],history[-10:]
 train_delta=abs(np.mean([r['train_loss'] for r in b])-np.mean([r['train_loss'] for r in a]))
 acc_delta=abs(np.mean([r['dev_accuracy'] for r in b])-np.mean([r['dev_accuracy'] for r in a]))
 nll_gain=np.mean([r['dev_nll'] for r in a])-np.mean([r['dev_nll'] for r in b])
 recent_gain=max(r['dev_accuracy'] for r in history[-10:])-max(r['dev_accuracy'] for r in history[:-10])
 passed=train_delta<=.002 and acc_delta<=.002 and nll_gain<=.01 and recent_gain<=.002
 return dict(converged=bool(passed),train_loss_window_difference=float(train_delta),dev_accuracy_window_difference=float(acc_delta),dev_nll_improvement=float(nll_gain),recent_best_accuracy_gain=float(recent_gain),windows=10,criteria='After 20+ epochs at minimum LR: absolute train CE window difference <= .002; dev accuracy mean difference <= .002; NLL gain <= .01; best accuracy gain <= .002. This is an operational plateau, not proof of a global optimum.')

def run(task,anneal=150,tail_min=20,tail_max=60):
 out=R/task;out.mkdir(parents=True,exist_ok=True)
 if (out/'completed.json').exists():print('Completed',task,flush=True);return
 seed_all(42);data=id_data(task);gen=torch.Generator();train=DataLoader(data['train'].dataset,batch_size=128,shuffle=True,num_workers=4,pin_memory=True,generator=gen,persistent_workers=False)
 source_split=Path(f'runs/pre3/splits/{task}.json')
 cfg=dict(task=task,seed=42,source='random initialization; no OE and no pretrained weights',train_count=45000,dev_count=3000,cal_count=2000,split_sha256=sha256(source_split),anneal_epochs=anneal,min_tail_epochs=tail_min,max_tail_epochs=tail_max,lr=.1,min_lr=1e-5,batch_size=128,momentum=.9,nesterov=True,weight_decay=.0005,precision='CUDA float16 autocast + GradScaler; parameters and validation in float32',selection='Highest ID development accuracy; dev NLL tie break. No OOD/calibration/test metrics used.',epoch_rng='Fresh deterministic epoch seed and worker generator; checkpoint resume only at complete epoch boundaries')
 path=out/'config.json'
 if path.exists():assert json.load(open(path))==cfg
 write_json(path,cfg)
 m=make_model(10 if task=='cifar10' else 100).cuda();opt=torch.optim.SGD(m.parameters(),lr=.1,momentum=.9,nesterov=True,weight_decay=.0005);scaler=torch.amp.GradScaler('cuda')
 history=[];best=(-1.,float('-inf'));best_epoch=None;total_time=0.
 if (out/'last.pt').exists():
  c=torch.load(out/'last.pt',map_location='cpu',weights_only=False);m.load_state_dict(c['model']);opt.load_state_dict(c['optimizer']);scaler.load_state_dict(c['scaler']);history=c['history'];best=tuple(c['best_key']);best_epoch=c['best_epoch'];total_time=c['total_seconds']
 for epoch in range(len(history)+1,anneal+tail_max+1):
  seed_all(42+epoch);gen.manual_seed(42+1009*epoch);start=time.time();m.train();total=correct=n=0;first_lr=None
  for step,(x,y) in enumerate(train):
   position=(epoch-1)+step/len(train);lr=1e-5+(.1-1e-5)*.5*(1+math.cos(math.pi*min(position/anneal,1.)))
   if first_lr is None:first_lr=lr
   for pg in opt.param_groups:pg['lr']=lr
   x,y=x.cuda(non_blocking=True),y.cuda(non_blocking=True);opt.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.float16):z=m(x);loss=F.cross_entropy(z,y)
   if not torch.isfinite(loss):raise RuntimeError('Non-finite ID loss')
   scaler.scale(loss).backward();scaler.step(opt);scaler.update()
   size=len(y);total+=float(loss.detach())*size;correct+=int((z.argmax(1)==y).sum());n+=size
  z,y=collect(m,data['dev']);dev_accuracy=float((z.argmax(1)==y).mean());nll=float(F.cross_entropy(torch.tensor(z),torch.tensor(y,dtype=torch.long)))
  elapsed=time.time()-start;total_time+=elapsed
  row=dict(epoch=epoch,lr=first_lr,train_loss=total/n,train_accuracy=correct/n,dev_accuracy=dev_accuracy,dev_nll=nll,seconds=elapsed);history.append(row)
  key=(dev_accuracy,-nll);ck=dict(model=m.state_dict(),id_dataset=task,seed=42,split_seed=42,epoch=epoch,config=cfg,dev_accuracy=dev_accuracy,dev_nll=nll)
  if key>best:
   best=key;best_epoch=epoch;torch.save(ck,out/'best.pt')
  diagnostic=plateau(history,anneal,tail_min)
  torch.save({**ck,'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'history':history,'best_key':best,'best_epoch':best_epoch,'total_seconds':total_time},out/'last.pt')
  write_json(out/'history.json',history);write_json(out/'convergence.json',diagnostic)
  print(json.dumps(dict(task=task,**row,best_epoch=best_epoch,best_dev_accuracy=best[0],converged=diagnostic['converged'])),flush=True)
  if diagnostic['converged']:break
 result=dict(config=cfg,epochs=len(history),best_epoch=best_epoch,best_dev_accuracy=best[0],best_dev_nll=-best[1],convergence=diagnostic,checkpoint_sha256=sha256(out/'best.pt'),total_seconds=total_time)
 write_json(out/'completed.json',result)
 if not diagnostic['converged']:raise RuntimeError(task+' reached max budget without passing the declared plateau check; do not call it converged')
 del m,data,train;torch.cuda.empty_cache()

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--tasks',nargs='+',default=['cifar100','cifar10']);p.add_argument('--anneal-epochs',type=int,default=150);p.add_argument('--min-tail',type=int,default=20);p.add_argument('--max-tail',type=int,default=60);a=p.parse_args()
 for task in a.tasks:run(task,a.anneal_epochs,a.min_tail,a.max_tail)
