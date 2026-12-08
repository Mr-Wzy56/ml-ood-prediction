import unittest
import numpy as np
from sklearn.metrics import roc_auc_score
from src.oe_bootstrap import ranked_auc
class BootstrapTests(unittest.TestCase):
    def test_weighted_ranks_match_explicit_resampled_observations_with_ties(self):
        i=np.array([.1,.5,.9]);o=np.array([.1,.5,.7]);wi=np.array([2,0,3]);wo=np.array([1,4,1])
        a,b=np.repeat(i,wi),np.repeat(o,wo)
        expected=roc_auc_score(np.r_[np.ones(len(a)),np.zeros(len(b))],np.r_[a,b])
        self.assertAlmostEqual(ranked_auc(i,o)(wi,wo),expected,places=14)
if __name__=='__main__':unittest.main()
