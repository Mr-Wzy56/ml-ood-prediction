"""Official-style OE fine-tuning reference, only after the ID parent has converged."""
import argparse,json,math,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets
from src.oe_scratch import GPUAugment,logits,R
from src.pre3_common import seed_all,prepare_split,aux_data,load_model,write_json,sha256
from src.metrics import detection_metrics

def run(task,weight=.5,source_mode="ce"):
 parent=R/f'{task}-ce';completed=json.load(open(parent/'completed.json'));assert completed['convergence']['converged']
 source_dir=parent if source_mode=='ce' else R/f'{task}-oe_w0p5'
 if source_mode!='ce':assert json.load(open(source_dir/'completed.json'))['convergence']['converged']
 tag='paper' if source_mode=='ce' else 'joint_refine'
 out=R/f'{task}-oe_{tag}_w{weight}';out.mkdir(parents=True,exist_ok=True)
 if (out/'completed.json').exists():return
 if (out/'history.json').exists():raise RuntimeError('Incomplete paper-reference run exists; preserve it')
 seed_all(42);aug=GPUAugment();split=prepare_split(task);cls=datasets.CIFAR10 if task=='cifar10' else datasets.CIFAR100;ds=cls('data',train=True)
 raw=torch.tensor(ds.data.transpose(0,3,1,2).copy(),device='cuda');labels=torch.tensor(ds.targets,device='cuda');ti=torch.tensor(split['id_train'],device='cuda');di=torch.tensor(split['id_dev'],device='cuda');tx,ty=raw[ti],labels[ti];dx,dy=aug.normalize(raw[di]),labels[di].cpu();del raw,labels
 keep=np.load('runs/oe_revision/300k_keep.npy');p=np.load('data/300K_random_images.npy',mmap_mode='r');pool=torch.tensor(np.asarray(p[keep]).transpose(0,3,1,2).copy(),device='cuda');del p
 av=torch.cat([x.cuda() for x,_ in aux_data(task)['val']]);source=source_dir/'best_id.pt';m,_=load_model(source);m.to(memory_format=torch.channels_last)
 cfg=dict(task=task,method='official-style OE fine-tuning after converged ID' if source_mode=='ce' else 'Joint-from-scratch OE followed by lower-weight OE refinement',source=str(source),source_sha256=sha256(source),parent_converged=True,epochs=10,weight=weight,lr=.001,batch_id=128,batch_aux=256,bn='joint',nesterov=True,augmentation='same GPU crop+flip as scratch runs',score='msp',aux_source='author cleaned 300K, exact duplicates removed',source_mode=source_mode,accuracy_gate=completed['best_dev_accuracy']-.01)
 write_json(out/'config.json',cfg);opt=torch.optim.SGD(m.parameters(),lr=.001,momentum=.9,nesterov=True,weight_decay=.0005);scaler=torch.amp.GradScaler('cuda');hist=[];best=None
 for ep in range(1,11):
  seed_all(42+ep);ig=torch.Generator(device='cuda').manual_seed(42+1009*ep);ag=torch.Generator(device='cuda').manual_seed(1000042+1009*ep);order=torch.randperm(len(tx),device='cuda',generator=ig);ao=torch.randperm(len(pool),device='cuda',generator=ag);m.train();start=time.time();losses=torch.zeros((),device='cuda')
  for step,idx in enumerate(order.split(128)):
   lr=1e-6+(.001-1e-6)*.5*(1+math.cos(math.pi*((ep-1)+step/math.ceil(len(tx)/128))/10))
   for pg in opt.param_groups:pg['lr']=lr
   x,y=aug(tx[idx],ig),ty[idx];ox=aug(pool[ao[step*256:(step+1)*256]],ag);opt.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.float16):z=m(torch.cat([x,ox]));loss=F.cross_entropy(z[:len(x)],y)+weight*(-F.log_softmax(z[len(x):].float(),dim=1).mean())
   scaler.scale(loss).backward();scaler.step(opt);scaler.update();losses+=loss.detach().float()
  z=logits(m,dx);oz=logits(m,av);acc=float((z.argmax(1)==dy).float().mean());met=detection_metrics(z.double().softmax(1).max(1).values.numpy(),oz.double().softmax(1).max(1).values.numpy());eligible=acc>=cfg['accuracy_gate'];row=dict(epoch=ep,dev_accuracy=acc,aux_msp=met,eligible=eligible,loss=float(losses)/len(order.split(128)),seconds=time.time()-start);hist.append(row)
  key=(int(eligible),met['auroc_id_positive'] if eligible else acc,-met['fpr95_ood']);ck=dict(model=m.state_dict(),id_dataset=task,seed=42,split_seed=42,epoch=ep,config=cfg)
  if best is None or key>best:best=key;torch.save(ck,out/'selected.pt');write_json(out/'selected.json',row)
  write_json(out/'history.json',hist);print(json.dumps(dict(task=task,weight=weight,**row)),flush=True)
 write_json(out/'completed.json',dict(config=cfg,selected=json.load(open(out/'selected.json')),checkpoint_sha256=sha256(out/'selected.pt')))
 del m,pool,av,tx,ty,dx,dy;torch.cuda.empty_cache()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--tasks',nargs='+',default=['cifar100','cifar10']);p.add_argument('--weight',type=float,default=.5);p.add_argument('--source-mode',choices=['ce','joint'],default='ce');a=p.parse_args()
 for t in a.tasks:run(t,a.weight,a.source_mode)
