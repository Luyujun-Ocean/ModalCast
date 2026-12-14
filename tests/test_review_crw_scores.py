import importlib.util
from pathlib import Path
import unittest


spec=importlib.util.spec_from_file_location('review_crw_scores',
    Path(__file__).resolve().parents[1]/'cloud/review_crw_scores.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
aggregate=module.aggregate_brier_rows


def row(seed,year=2018,n=1,events=1,brier=0.,ref=.25):
    return dict(lead=84,lag=14,model='ModalCast',seed=seed,year=year,
                n=n,events=events,brier=brier,climatology_brier=ref)


class SeedScoringTests(unittest.TestCase):
    def test_scores_are_averaged_without_probability_pooling_or_case_duplication(self):
        # One event, forecasts p=1 and p=0: mean BS=.5; pooled p=.5 has BS=.25.
        result=aggregate([row(2026,brier=0.),row(2027,brier=1.)])[0]
        self.assertEqual(result['brier'],.5)
        self.assertEqual(result['bss'],-1.)
        self.assertEqual((result['n'],result['events'],result['n_seeds']),(1,1,2))

    def test_years_weighted_by_cases_and_bss_uses_aggregated_scores(self):
        rows=[row(2026,brier=0.),row(2027,brier=1.),
              row(2026,2019,3,0,.5,.5),row(2027,2019,3,0,.5,.5)]
        result=aggregate(rows)[0]
        self.assertEqual(result['n'],4)
        self.assertEqual(result['event_rate'],.25)
        self.assertEqual(result['brier'],.5)
        self.assertEqual(result['climatology_brier'],.4375)
        self.assertAlmostEqual(result['bss'],-1/7)

    def test_missing_seed_year_is_rejected(self):
        with self.assertRaises(ValueError):
            aggregate([row(2026),row(2027),row(2026,2019)])

    def test_unequal_cases_or_reference_is_rejected(self):
        for second in (row(2027,n=2),row(2027,events=0),row(2027,ref=.5)):
            with self.subTest(second=second),self.assertRaises(ValueError):
                aggregate([row(2026),second])

    def test_single_fixed_reference_keeps_one_case_count(self):
        result=aggregate([row(None,n=10,events=2,brier=.2,ref=.2)])[0]
        self.assertEqual(result['n'],10)
        self.assertEqual(result['bss'],0.)
        self.assertIsNone(result['n_seeds'])
        self.assertEqual(result['n_forecast_replicates'],1)


if __name__=='__main__':
    unittest.main()
