import importlib.util
from pathlib import Path
import unittest
import numpy as np

spec=importlib.util.spec_from_file_location('review_pairwise',
    Path(__file__).resolve().parents[1]/'cloud/review_pairwise.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

REGIONS=('SCS','CT','GBR','CAR')
DATES=np.arange('2020-01-01','2020-01-05',dtype='datetime64[D]')


class PairedScoreTests(unittest.TestCase):
    def test_brier_scores_each_seed_before_averaging(self):
        p=np.array([[[1.,0.]],[[0.,1.]]]);obs=np.array([[1.,0.]])
        np.testing.assert_allclose(module.mean_seed_brier(p,obs),[[.5,.5]])
        self.assertFalse(np.allclose(module.mean_seed_brier(p,obs),(p.mean(0)-obs)**2))

    def test_seed_shape_must_match_common_observations(self):
        with self.assertRaises(ValueError):module.mean_seed_brier(np.zeros((2,3)),np.zeros((2,3)))

    def test_aggregate_preserves_opposing_regional_covariation(self):
        values=[np.array([1.,-2.,3.,-4.]),np.array([-1.,2.,-3.,4.]),np.zeros(4),np.zeros(4)]
        rows={reg:dict(dates=DATES,delta=delta) for reg,delta in zip(REGIONS,values)}
        dates,delta=module.equal_region_daily_difference(rows,REGIONS)
        np.testing.assert_array_equal(dates,DATES)
        np.testing.assert_allclose(delta,0.)

    def test_common_dates_and_equal_region_weighting(self):
        rows={reg:dict(dates=DATES,delta=np.full(4,value)) for reg,value in zip(REGIONS,[0.,4.,8.,12.])}
        rows['SCS']=dict(dates=DATES[1:],delta=np.array([0.,0.,0.]))
        dates,delta=module.equal_region_daily_difference(rows,REGIONS)
        np.testing.assert_array_equal(dates,DATES[1:])
        np.testing.assert_allclose(delta,6.)

    def test_missing_region_is_not_a_four_region_mean(self):
        with self.assertRaises(ValueError):
            module.equal_region_daily_difference({'SCS':dict(dates=DATES,delta=np.zeros(4))},REGIONS)

    def test_duplicate_dates_and_gaps_are_rejected(self):
        for bad in (np.array(['2020-01-01','2020-01-01'],dtype='datetime64[D]'),
                    np.array(['2020-01-01','2020-01-03'],dtype='datetime64[D]')):
            rows={reg:dict(dates=bad,delta=np.zeros(2)) for reg in REGIONS}
            with self.subTest(dates=bad),self.assertRaises(ValueError):
                module.equal_region_daily_difference(rows,REGIONS)


if __name__=='__main__':unittest.main()
