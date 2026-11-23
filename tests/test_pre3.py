import unittest
import tempfile
from pathlib import Path
from src.data import read_excluded_classes
import numpy as np
import torch
from src.metrics import detection_metrics
from src.pre3_common import score, risk_curve, prepare_split


class MetricsAndProtocolTests(unittest.TestCase):
    def test_exclusion_inline_comments(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'exclude.txt'
            p.write_text('# heading\n n01234  # animal\nn05678\n\n')
            self.assertEqual(read_excluded_classes(p), {'n01234', 'n05678'})
            with self.assertRaises(FileNotFoundError):
                read_excluded_classes(Path(d) / 'missing')

    def test_score_direction_and_common_logit_shift(self):
        z = np.array([[2., 0.], [1., 0.]])
        np.testing.assert_allclose(score(z, 'msp'), score(z + 10, 'msp'))
        np.testing.assert_allclose(score(z + 10, 'energy'), score(z, 'energy') + 10)
        m = detection_metrics(np.array([3, 4, 5]), np.array([-3, -2]))
        self.assertEqual(m['auroc_id_positive'], 1.)
        self.assertEqual(m['fpr95_ood'], 0.)

    def test_full_curve_and_tie_policy(self):
        cov, risk = risk_curve([3., 2., 1.], [True, False, False])
        np.testing.assert_allclose(cov, [1/3, 2/3, 1])
        np.testing.assert_allclose(risk, [0, .5, 2/3])
        _, tied = risk_curve([1., 1.], [False, True])
        np.testing.assert_allclose(tied, [1., .5])
        with self.assertRaises(ValueError):
            risk_curve([], [])

    @unittest.skipUnless(torch.cuda.is_available(), 'GPU training smoke test')
    def test_frozen_bn_training_keeps_statistics_and_updates_weights(self):
        from src.pre3_train import train_epoch
        from torch import nn
        torch.manual_seed(7)
        model=nn.Sequential(nn.Conv2d(3,4,1),nn.BatchNorm2d(4),nn.ReLU(),
                            nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(4,2)).cuda()
        bn=model[1]
        before=(bn.running_mean.clone(),bn.running_var.clone(),bn.num_batches_tracked.clone())
        old=model[-1].weight.detach().clone()
        opt=torch.optim.SGD(model.parameters(),lr=.1)
        batch=[(torch.randn(8,3,4,4),torch.tensor([0,1,0,1,0,1,0,1]))]
        train_epoch(model,batch,batch,opt,dict(bn='frozen',method='oe',weight=.1,in_margin=-5.,out_margin=-1.))
        self.assertTrue(torch.equal(before[0],bn.running_mean))
        self.assertTrue(torch.equal(before[1],bn.running_var))
        self.assertTrue(torch.equal(before[2],bn.num_batches_tracked))
        self.assertFalse(torch.equal(old,model[-1].weight))

    def test_actual_filtered_dataset_counts(self):
        from src.data import tinyimagenet_outliers
        for task,n in [('cifar10',88500),('cifar100',80500)]:
            dl=tinyimagenet_outliers('data/tiny-imagenet-200/train',workers=0,
                                    exclude_file=f'data/tinyimagenet_exclude_{task}.txt')
            self.assertEqual(len(dl.dataset),n)

    def test_temperature_fit_preserves_predictions(self):
        from src.pre3_evaluate import fit_temperature
        z = np.array([[8., 0.], [0., 8.], [8., 0.], [0., 8.]])
        y = np.array([0, 1, 1, 1])
        result = fit_temperature(z, y)
        self.assertGreater(result['temperature'], 0)
        self.assertLessEqual(result['cal_nll_after'], result['cal_nll_before'] + 1e-7)
        np.testing.assert_array_equal(z.argmax(1), (z / result['temperature']).argmax(1))

    def test_splits_are_disjoint_and_match_pre2(self):
        perm = torch.randperm(50000, generator=torch.Generator().manual_seed(42)).tolist()
        for task in ['cifar10', 'cifar100']:
            s = prepare_split(task)
            train, dev, cal = map(set, [s['id_train'], s['id_dev'], s['id_cal']])
            self.assertEqual(len(train), 45000)
            self.assertEqual(len(dev), 3000)
            self.assertEqual(len(cal), 2000)
            self.assertFalse(train & dev or train & cal or dev & cal)
            self.assertEqual(s['id_train'], perm[5000:])
            self.assertEqual(s['id_dev'] + s['id_cal'], perm[:5000])
            self.assertFalse(set(s['aux_train_classes']) & set(s['aux_val_classes']))
            self.assertEqual(len(s['aux_train_classes']) + len(s['aux_val_classes']),
                             177 if task == 'cifar10' else 161)

if __name__ == '__main__':
    unittest.main()
