"""Regression checks for the DHW manuscript statistical correction."""
import sys
import unittest
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_exports import paired_year_bootstrap
from auc_bootstrap import wauc


class StatisticsChecks(unittest.TestCase):
    def test_weighted_bootstrap_matches_explicit_day_duplication(self):
        dates = np.array(["2015-12-31", "2016-01-01", "2017-01-01"], dtype="datetime64[D]")
        a,b = np.array([0.,4.,100.]),np.array([1.,1.,1.])
        got = paired_year_bootstrap(a,b,dates,np.random.default_rng(7),n_boot=500)
        # First two dates belong to forecast year 2016; the third belongs to 2017.
        groups = [np.array([0,1]),np.array([2])]
        draw = np.random.default_rng(7).integers(0,2,size=(500,2))
        explicit=[]
        for choices in draw:
            idx=np.concatenate([groups[j] for j in choices])
            explicit.append(np.sqrt(a[idx].mean())-np.sqrt(b[idx].mean()))
        self.assertEqual(got["n_years"],2)
        self.assertAlmostEqual(got["diff"],np.sqrt(a.mean())-np.sqrt(b.mean()))
        np.testing.assert_allclose([got["ci_lo"],got["ci_hi"]],np.percentile(explicit,[2.5,97.5]))

    def test_identical_predictions_have_zero_difference_and_interval(self):
        dates=np.array(["2015-12-31","2016-12-31","2017-12-31"],dtype="datetime64[D]")
        a=np.array([0.,4.,9.])
        got=paired_year_bootstrap(a,a,dates,np.random.default_rng(1))
        self.assertEqual((got["diff"],got["ci_lo"],got["ci_hi"]),(0.,0.,0.))

    def test_dhw_is_not_convex(self):
        x=np.array([0.9,1.1])
        g=lambda v:v*(v>=1)
        self.assertGreater(g(x.mean()),g(x).mean())
        # Positive-part HotSpot, by contrast, respects the mean inequality.
        self.assertLessEqual(np.maximum(x.mean(),0),np.maximum(x,0).mean())

    def test_site_bootstrap_auc_matches_duplicated_surveys_with_ties(self):
        score=np.array([0.,0.5,0.5,1.,1.])
        y=np.array([0,1,0,1,0])
        weights=np.array([[2,2,1,1,1],[0,0,3,2,2]])
        actual=wauc(score,y,weights)
        expected=[]
        for w in weights:
            idx=np.repeat(np.arange(len(y)),w)
            expected.append(roc_auc_score(y[idx],score[idx]))
        np.testing.assert_allclose(actual,expected)


if __name__=="__main__":
    unittest.main()
