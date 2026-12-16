import unittest

import numpy as np
import pandas as pd

from ai.features import build_features, FEATURE_COLUMNS
from ai.model_quality import checked_folds, holdout_quality, training_windows
from ai.temporal_validation import PurgedTimestampSplit


class ModelQualityTests(unittest.TestCase):
    def setUp(self):
        times = pd.date_range('2025-01-01', periods=1000, freq='h', tz='UTC')
        self.rows = pd.DataFrame({'target': [0, 1] * len(times)}, index=times.repeat(2))
        self.gap = pd.Timedelta(hours=48)

    def test_multi_symbol_threshold_isolation(self):
        fit, threshold, test = training_windows(self.rows, self.gap)
        self.assertLess(fit.index.max() + self.gap, threshold.index.min())
        self.assertLess(threshold.index.max() + self.gap, test.index.min())
        for part in (fit, threshold, test):
            self.assertTrue(part.index.value_counts().eq(2).all())
        for n in (3, 4):
            cv = PurgedTimestampSplit(n, self.gap)
            for tr, va in checked_folds(cv, fit, fit.target):
                self.assertLess(fit.index[tr].max() + self.gap, fit.index[va].min())
                self.assertLess(fit.index[va].max(), threshold.index.min())

    def test_one_class_fold_rejected(self):
        self.rows.iloc[:400, 0] = 0
        with self.assertRaises(ValueError):
            checked_folds(PurgedTimestampSplit(4, self.gap), self.rows, self.rows.target)

    def test_reject_invalid_or_uninformative_holdout(self):
        for labels, scores in [([1, 1], [.2, .8]), ([0, 1], [.5, .5]), ([0, 1], [.9, .1]),
                               ([0, 1], [np.nan, .8]), ([0, 1], [.2, 1.01])]:
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                holdout_quality(labels, scores)
        report = holdout_quality([0, 1], [.1, .9])
        self.assertEqual(report["roc_auc"], 1.)
        self.assertAlmostEqual(report["brier_score"], .01)

    def test_future_candles_cannot_change_past_features(self):
        idx = self.rows.index.unique()
        rng = np.random.default_rng(42)
        price = 100 + rng.normal(size=len(idx))
        asset = pd.DataFrame(dict(open=price, high=price+1, low=price-1, close=price,
                                  volume=rng.uniform(1, 50, len(idx))), index=idx)
        btc = asset * 2
        expected = build_features(asset.iloc[:500], btc.iloc[:500])[FEATURE_COLUMNS]
        asset.iloc[500:] *= 10
        btc.iloc[500:] /= 5
        actual = build_features(asset, btc).iloc[:500][FEATURE_COLUMNS]
        pd.testing.assert_frame_equal(expected, actual)
