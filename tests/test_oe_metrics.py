import unittest
import numpy as np
from src.metrics import detection_metrics
from src.oe_metrics import paper_metrics
class PaperMetricsTests(unittest.TestCase):
 def test_two_fpr95_conventions_are_distinct(self):
  ids=np.array([.9,.8,.7,.1]);out=np.array([.6,.5,.4,.3]);old=detection_metrics(ids,out);paper=paper_metrics(ids,out)
  self.assertEqual(old['fpr95_ood'],1.);self.assertEqual(paper['fpr95_paper'],.25)
  self.assertEqual(old['auroc_id_positive'],paper['auroc_ood_positive']);self.assertEqual(paper['auroc_ood_positive'],.75)
 def test_perfect_and_reversed_ranking(self):
  p=paper_metrics([.8,.9],[.1,.2]);self.assertEqual(p['auroc_ood_positive'],1.);self.assertEqual(p['fpr95_paper'],0.)
  p=paper_metrics([.1,.2],[.8,.9]);self.assertEqual(p['auroc_ood_positive'],0.);self.assertEqual(p['fpr95_paper'],1.)
if __name__=='__main__':unittest.main()
