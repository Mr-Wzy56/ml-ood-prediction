import unittest
import torch
import torch.nn.functional as F
class OERevisionTests(unittest.TestCase):
 def test_official_uniform_loss_value_and_gradient(self):
  z=torch.tensor([[4.,-2.,.5],[.1,.2,.3]],requires_grad=True)
  ours=-F.log_softmax(z,dim=1).mean()
  official=-(z.mean(1)-torch.logsumexp(z,dim=1)).mean()
  self.assertTrue(torch.allclose(ours,official))
  g1=torch.autograd.grad(ours,z,retain_graph=True)[0]
  g2=torch.autograd.grad(official,z)[0]
  self.assertTrue(torch.allclose(g1,g2,atol=1e-7))
  self.assertGreater(float(g1[0,0]),0.)
 def test_joint_batch_uses_only_id_labels(self):
  x=torch.randn(6,4,requires_grad=True);labels=torch.tensor([0,2])
  loss=F.cross_entropy(x[:2],labels)+.5*(-F.log_softmax(x[2:],1).mean())
  loss.backward();self.assertTrue(torch.isfinite(x.grad).all());self.assertEqual(tuple(x.grad.shape),(6,4))
if __name__=='__main__':unittest.main()
