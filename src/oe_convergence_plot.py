"""ID-only convergence evidence, separate from the main OOD presentation figures."""
from pathlib import Path
import json
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
 r=Path('runs/oe_scratch');out=r/'evidence';out.mkdir(exist_ok=True)
 plt.rcdefaults();f,ax=plt.subplots(2,2,figsize=(12,7))
 for j,t in enumerate(['cifar10','cifar100']):
  p=r/f'{t}-ce/history.json'
  if not p.exists():
   for a in ax[:,j]:a.set_title(t.upper()+' (not started)');a.axis('off')
   continue
  h=json.load(open(p));x=[v['epoch'] for v in h]
  ax[0,j].plot(x,[v['train_loss'] for v in h],label='ID training CE')
  ax[0,j].plot(x,[v['dev_nll'] for v in h],label='ID development NLL')
  ax[0,j].set_ylabel('loss');ax[0,j].set_title(t.upper()+' ID-only baseline')
  ax[1,j].plot(x,[v['train_accuracy'] for v in h],label='training accuracy')
  ax[1,j].plot(x,[v['dev_accuracy'] for v in h],label='development accuracy')
  ax[1,j].set_ylabel('accuracy');ax[1,j].set_xlabel('epoch')
  for a in ax[:,j]:a.axvline(100,ls=':',color='gray',label='minimum LR begins');a.grid(alpha=.25);a.legend(fontsize=8)
 f.suptitle('ID convergence evidence: no OOD or test metrics used');f.tight_layout()
 for ext in ['png','pdf']:f.savefig(out/f'id_convergence.{ext}',dpi=140)
 plt.close(f)
if __name__=='__main__':main()
