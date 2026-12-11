import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from test_foundation import candles


class WalkForwardTests(unittest.TestCase):
    def test_windows_have_embargo_and_disjoint_test_periods(self):
        from backtest.walk_forward_plan import WalkForwardSpec, plan_folds
        spec = WalkForwardSpec(train_bars=555, validation_bars=125, test_bars=125, embargo=24)
        folds = plan_folds(1050, spec)
        self.assertEqual(len(folds), 3)
        for fold in folds:
            self.assertLess(fold.fit_end, fold.validation_start)
            self.assertEqual(fold.test_start - fold.validation_end, 24)
        for previous, following in zip(folds, folds[1:]):
            self.assertEqual(previous.test_end, following.test_start)

    def test_insufficient_or_overlapping_spec_is_rejected(self):
        from backtest.walk_forward_plan import WalkForwardSpec, plan_folds
        with self.assertRaises(ValueError):
            plan_folds(555, WalkForwardSpec())
        with self.assertRaises(ValueError):
            WalkForwardSpec(embargo=5, horizon=12)

    def test_fitting_and_selection_cannot_read_the_current_test_period(self):
        from backtest.walk_forward import run_walk_forward
        from backtest.walk_forward_plan import WalkForwardSpec
        from ai.features import FEATURE_COLUMNS
        frame = candles(1050)
        frame['volume'] = 55.
        for name in FEATURE_COLUMNS:
            if name not in frame:
                frame[name] = 1.
        seen = []

        class Predictor:
            is_ready = True
            optimal_threshold_pct = 42.

            def predict_batch_probabilities(self, features):
                return np.full(len(features), 75.)

        def fit(history, horizon):
            seen.append(history.index[-1])
            return Predictor(), {'fit_rows': len(history), 'label_data_end': history.index[-1].isoformat()}

        spec = WalkForwardSpec(train_bars=555, validation_bars=125, test_bars=125,
                               embargo=24, max_folds=3)
        with patch('backtest.walk_forward.build_features', side_effect=lambda df, **kw: df), \
             patch('backtest.walk_forward.fit_fold_model', side_effect=fit):
            original = run_walk_forward(frame, frame, 'BTC/USDT', '1h', spec)
            changed = frame.copy()
            changed.loc[changed.index >= frame.index[579], 'close'] = 101.5
            perturbed = run_walk_forward(changed, changed, 'BTC/USDT', '1h', spec)
        self.assertEqual(original['folds'][0]['selected_params'], perturbed['folds'][0]['selected_params'])
        self.assertLess(seen[0], pd.Timestamp(original['folds'][0]['test_start']))
        self.assertEqual(original['validation_mode'], 'walk_forward')
        self.assertEqual(original['model_family'], 'fresh_lightgbm')
        for previous, following in zip(original['folds'], original['folds'][1:]):
            self.assertEqual(previous['final_capital'], following['initial_capital'])
        self.assertEqual(original['tested_folds'], 3)

    def test_fresh_fit_discards_labels_whose_horizon_crosses_fit_boundary(self):
        from ai.walk_forward_model import fit_fold_model
        from ai.features import FEATURE_COLUMNS
        frame = candles(555)
        for name in FEATURE_COLUMNS:
            if name not in frame:
                frame[name] = np.sin(np.arange(len(frame)) / 9.)
        frame['high'] = 106. + np.sin(np.arange(len(frame))) * 5.
        frame['low'] = 98. - np.cos(np.arange(len(frame))) * 4.
        predictor, metadata = fit_fold_model(frame, horizon=12)
        self.assertTrue(predictor.is_ready)
        self.assertLessEqual(pd.Timestamp(metadata['fit_end']), frame.index[-13])
        self.assertEqual(metadata['label_data_end'], frame.index[-1].isoformat())
        probabilities = predictor.predict_batch_probabilities(frame)
        self.assertTrue(np.isfinite(probabilities).all())
