"""Matched from-scratch CE / CE+OE, fast standard GPU augmentation.

The main official script uses ID pretraining then fine-tuning. Appendix C also
studies joint training from scratch; mode=oe follows that setting on our backbone/data.
"""
import argparse,json,math,time,hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets
from src.model import make_model
from src.pre3_common import seed_all,prepare_split,aux_data,write_json,sha256
from src.metrics import detection_metrics
from src.id_converge import plateau
from src.data import MEAN,STD
R=Path('runs/oe_scratch')

class GPUAugment:
 def __init__(self,device='cuda'):
  self.mean=torch.tensor(MEAN,device=device).view(1,3,1,1);self.std=torch.tensor(STD,device=device).view(1,3,1,1)
 def normalize(self,x):return (x.float()/255-self.mean)/self.std
 def __call__(self,x,gen):
  n=len(x);x=F.pad(x,(4,4,4,4)).permute(0,2,3,1)
  top=torch.randint(9,(n,1,1),device=x.device,generator=gen);left=torch.randint(9,(n,1,1),device=x.device,generator=gen)
  r=top+torch.arange(32,device=x.device).view(1,32,1);c=left+torch.arange(32,device=x.device).view(1,1,32)
  x=x[torch.arange(n,device=x.device).view(n,1,1),r,c,:].permute(0,3,1,2)
  flip=torch.rand((n,1,1,1),device=x.device,generator=gen)<.5
  return self.normalize(torch.where(flip,x.flip(3),x)).contiguous(memory_format=torch.channels_last)

@torch.no_grad()
def logits(model,x,batch=256):
 model.eval();out=[]
 for chunk in x.split(batch):out.append(model(chunk.contiguous(memory_format=torch.channels_last)).float().cpu())
 return torch.cat(out)

def run(task,mode,weight=.5,anneal=100,tail_min=20,tail_max=60):
 name='ce' if mode=='ce' else 'oe_w'+str(weight).replace('.','p');out=R/f'{task}-{name}';out.mkdir(parents=True,exist_ok=True)
 if (out/'completed.json').exists():print('Completed',out,flush=True);return
 seed_all(42);aug=GPUAugment();split=prepare_split(task);cls=datasets.CIFAR10 if task=='cifar10' else datasets.CIFAR100;ds=cls('data',train=True,download=False)
 raw=torch.tensor(ds.data.transpose(0,3,1,2).copy(),device='cuda');labels=torch.tensor(ds.targets,device='cuda');ti=torch.tensor(split['id_train'],device='cuda');di=torch.tensor(split['id_dev'],device='cuda')
 tx,ty=raw[ti],labels[ti];dx=aug.normalize(raw[di]);dy=labels[di].cpu();del raw,labels
 pool=None;av=None
 if mode=='oe':
  keep=np.load('runs/oe_revision/300k_keep.npy');a=np.load('data/300K_random_images.npy',mmap_mode='r')
  pool=torch.tensor(np.asarray(a[keep]).transpose(0,3,1,2).copy(),device='cuda');del a
  av=torch.cat([x.cuda() for x,_ in aux_data(task)['val']]);print(task,name,'aux pool',len(pool),'validation',len(av),flush=True)
 m=make_model(10 if task=='cifar10' else 100).cuda().to(memory_format=torch.channels_last)
 initial_hash=hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in m.state_dict().values())).hexdigest()
 cfg=dict(task=task,mode=mode,weight=weight if mode=='oe' else 0.,seed=42,initialization='random; same parameter initialization as matched CE',initial_state_sha256=initial_hash,anneal_epochs=anneal,min_tail=tail_min,max_tail=tail_max,lr=.1,min_lr=1e-5,batch_id=128,batch_aux=256 if mode=='oe' else 0,momentum=.9,nesterov=True,weight_decay=.0005,precision='float16 autocast + GradScaler; float32 parameters and validation',layout='channels_last',augmentation='per-image uniform random 32px crop after 4px zero padding, then independent horizontal flip p=.5; GPU implementation',id_rng='Dedicated ID generator seed 42+1009*epoch; same ID shuffle, crops and flips for CE and OE',aux_source='author cleaned 300K, exact duplicates removed' if mode=='oe' else None,aux_audit_sha256=sha256('runs/oe_revision/300k_audit.json') if mode=='oe' else None,split_sha256=sha256(f'runs/pre3/splits/{task}.json'),primary_score='MSP for every model',selection='CE by ID development accuracy/NLL; OE checkpoints recorded every 5 epochs for later accuracy-constrained auxiliary validation selection. Convergence uses ID metrics only.')
 if mode=='oe' and (R/f'{task}-ce/config.json').exists():
  assert json.load(open(R/f'{task}-ce/config.json'))['initial_state_sha256']==initial_hash,'CE/OE random initializations differ'
 if (out/'config.json').exists():assert json.load(open(out/'config.json'))==cfg
 write_json(out/'config.json',cfg);opt=torch.optim.SGD(m.parameters(),lr=.1,momentum=.9,nesterov=True,weight_decay=.0005);scaler=torch.amp.GradScaler('cuda');hist=[];best=(-1.,float('-inf'));best_epoch=None;seconds=0.
 if (out/'last.pt').exists():
  ck=torch.load(out/'last.pt',map_location='cpu',weights_only=False);m.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);scaler.load_state_dict(ck['scaler']);hist=ck['history'];best=tuple(ck['best_key']);best_epoch=ck['best_epoch'];seconds=ck['total_seconds']
 for ep in range(len(hist)+1,anneal+tail_max+1):
  seed_all(42+ep);ig=torch.Generator(device='cuda').manual_seed(42+1009*ep);ag=torch.Generator(device='cuda').manual_seed(1000042+1009*ep)
  order=torch.randperm(len(tx),device='cuda',generator=ig);ao=torch.randperm(len(pool),device='cuda',generator=ag) if pool is not None else None
  sums=torch.zeros(4,device='cuda');n=0;start=time.time();m.train()
  for step,idx in enumerate(order.split(128)):
   x,y=aug(tx[idx],ig),ty[idx];position=(ep-1)+step/math.ceil(len(tx)/128);lr=1e-5+(.1-1e-5)*.5*(1+math.cos(math.pi*min(position/anneal,1.)))
   for pg in opt.param_groups:pg['lr']=lr
   opt.zero_grad(set_to_none=True)
   if pool is not None:ox=aug(pool[ao[step*256:(step+1)*256]],ag)
   with torch.autocast('cuda',dtype=torch.float16):
    if pool is not None:
     z=m(torch.cat([x,ox]));iz,oz=z[:len(x)],z[len(x):];oe=-F.log_softmax(oz.float(),dim=1).mean()
    else:iz=m(x);oe=iz.new_zeros((),dtype=torch.float32)
    ce=F.cross_entropy(iz,y);loss=ce+(weight*oe if mode=='oe' else 0.)
   scaler.scale(loss).backward();scaler.step(opt);scaler.update();size=len(y)
   sums+=torch.stack([loss.detach().float()*size,ce.detach().float()*size,oe.detach().float()*size,(iz.argmax(1)==y).sum().float()]);n+=size
  vals=sums.cpu().numpy()/n
  if not np.isfinite(vals).all():raise RuntimeError('Nonfinite training statistics')
  z=logits(m,dx);acc=float((z.argmax(1)==dy).float().mean());nll=float(F.cross_entropy(z,dy));elapsed=time.time()-start;seconds+=elapsed
  row=dict(epoch=ep,lr=lr,train_loss=float(vals[1]),train_total_loss=float(vals[0]),train_oe_loss=float(vals[2]),train_accuracy=float(vals[3]),dev_accuracy=acc,dev_nll=nll,seconds=elapsed)
  key=(acc,-nll);ck=dict(model=m.state_dict(),id_dataset=task,seed=42,split_seed=42,epoch=ep,config=cfg,dev_accuracy=acc,dev_nll=nll)
  if key>best:best=key;best_epoch=ep;torch.save(ck,out/'best_id.pt')
  if mode=='oe' and ep%5==0:
   az=logits(m,av);ids=z.double().softmax(1).max(1).values.numpy();os=az.double().softmax(1).max(1).values.numpy();row['aux_msp']=detection_metrics(ids,os)
   candidate=out/'candidates'/f'epoch_{ep:03}.pt';candidate.parent.mkdir(exist_ok=True);torch.save(ck,candidate)
  hist.append(row);diag=plateau(hist,anneal,tail_min)
  torch.save({**ck,'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'history':hist,'best_key':best,'best_epoch':best_epoch,'total_seconds':seconds},out/'last.pt');write_json(out/'history.json',hist);write_json(out/'convergence.json',diag)
  print(json.dumps(dict(task=task,mode=mode,weight=cfg['weight'],**row,best_epoch=best_epoch,best_dev_accuracy=best[0],converged=diag['converged'])),flush=True)
  if diag['converged'] and ep%5==0:break
 result=dict(config=cfg,epochs=len(hist),best_epoch=best_epoch,best_dev_accuracy=best[0],convergence=diag,total_seconds=seconds,best_id_sha256=sha256(out/'best_id.pt'));write_json(out/'completed.json',result)
 if not diag['converged']:raise RuntimeError('Budget exhausted without measured plateau: '+str(out))
 del m,tx,ty,dx,dy,pool,av;torch.cuda.empty_cache()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=['ce','oe'],required=True);p.add_argument('--tasks',nargs='+',default=['cifar100','cifar10']);p.add_argument('--weight',type=float,default=.5);a=p.parse_args()
 for task in a.tasks:run(task,a.mode,a.weight)
