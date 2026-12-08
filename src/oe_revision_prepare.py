"""Check author-provided auxiliary pool and remove exact ID/validation duplicates."""
from pathlib import Path
import hashlib,json
import numpy as np
from PIL import Image
from torchvision import datasets
from src.pre3_common import write_json,sha256,prepare_split

def main():
 r=Path('runs/oe_revision');r.mkdir(parents=True,exist_ok=True);pool=np.load('data/300K_random_images.npy',mmap_mode='r')
 assert pool.shape==(300000,32,32,3) and pool.dtype==np.uint8
 forbidden=set();counts={}
 for cls in [datasets.CIFAR10,datasets.CIFAR100]:
  for train in [True,False]:
   ds=cls('data',train=train,download=False)
   for x in ds.data:forbidden.add(hashlib.sha256(x.tobytes()).digest())
 classes=set()
 for task in ['cifar10','cifar100']:classes.update(prepare_split(task)['aux_val_classes'])
 for c in sorted(classes):
  for p in (Path('data/tiny-imagenet-200/train')/c/'images').glob('*.JPEG'):
   a=np.asarray(Image.open(p).convert('RGB').resize((32,32),Image.Resampling.BILINEAR));forbidden.add(hashlib.sha256(a.tobytes()).digest())
 keep=[];removed=[]
 for i,x in enumerate(pool):
  (removed if hashlib.sha256(x.tobytes()).digest() in forbidden else keep).append(i)
 np.save(r/'300k_keep.npy',np.array(keep,dtype=np.int64))
 write_json(r/'300k_audit.json',dict(source='https://people.eecs.berkeley.edu/~hendrycks/300K_random_images.npy',source_sha256=sha256('data/300K_random_images.npy'),shape=list(pool.shape),retained=len(keep),removed_exact_duplicates=len(removed),removed_indices=removed,
 validation='No exact pixel overlap with CIFAR10/100 train/test or resized Tiny ImageNet auxiliary validation. No guarantee of zero semantic overlap; 300K is author-curated, unlabelled.',index_sha256=sha256(r/'300k_keep.npy')))
 print('300K audit:',len(keep),'retained;',len(removed),'duplicates removed',flush=True)
if __name__=='__main__':main()
