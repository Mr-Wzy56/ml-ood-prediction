import unittest
import torch
import numpy as np
from src.oe_scratch import GPUAugment
from src.id_converge import plateau
from src.data import MEAN,STD
class ScratchTests(unittest.TestCase):
 @unittest.skipUnless(torch.cuda.is_available(),'GPU augmentation')
 def test_gpu_augmentation_is_a_valid_padded_crop_and_flip(self):
  x=(torch.arange(3*32*32,device='cuda')%251).byte().reshape(1,3,32,32)
  aug=GPUAugment();y=aug(x,torch.Generator(device='cuda').manual_seed(7))
  reconstructed=((y*torch.tensor(STD,device='cuda').view(1,3,1,1)+torch.tensor(MEAN,device='cuda').view(1,3,1,1))*255).round().byte()
  padded=torch.nn.functional.pad(x,(4,4,4,4));valid=False
  for top in range(9):
   for left in range(9):
    c=padded[:,:,top:top+32,left:left+32]
    if torch.equal(reconstructed,c) or torch.equal(reconstructed,c.flip(3)):valid=True
  self.assertTrue(valid)
 @unittest.skipUnless(torch.cuda.is_available(),'GPU augmentation')
 def test_oe_aux_randomness_does_not_change_id_batches(self):
  x=torch.randint(256,(8,3,32,32),device='cuda',dtype=torch.uint8);aug=GPUAugment()
  g1=torch.Generator(device='cuda').manual_seed(11);g2=torch.Generator(device='cuda').manual_seed(11);ga=torch.Generator(device='cuda').manual_seed(99)
  p1=torch.randperm(8,device='cuda',generator=g1);p2=torch.randperm(8,device='cuda',generator=g2)
  a=aug(x[p1],g1);aug(x,ga);b=aug(x[p2],g2);self.assertTrue(torch.equal(a,b))
 def test_convergence_requires_a_low_lr_plateau(self):
  h=[dict(train_loss=.01,dev_accuracy=.8,dev_nll=.7) for _ in range(120)]
  self.assertFalse(plateau(h[:119],100,20)['converged']);self.assertTrue(plateau(h,100,20)['converged'])
  for i in range(100,120):h[i]['train_loss']=.1-(i-100)*.003
  self.assertFalse(plateau(h,100,20)['converged'])
if __name__=='__main__':unittest.main()
