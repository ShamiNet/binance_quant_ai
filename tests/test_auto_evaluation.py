import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from ai.auto_evaluation import prospective_rows
from ai.features import FEATURE_COLUMNS


class AutoEvaluationTests(unittest.TestCase):
    def dataset(self):
        index = pd.date_range('2026-01-01', periods=230, freq='h', tz='UTC')
        frame = pd.DataFrame({key: np.ones(len(index)) for key in FEATURE_COLUMNS}, index=index)
        for key, value in dict(open=101., high=103., low=99., close=102., volume=55.,
                               ema_20=98., ema_50=95., macd_hist=1., atr_14=2.).items():
            frame[key] = value
        return frame

    def test_only_fixed_future_window_is_evaluated(self):
        frame = self.dataset()
        created = frame.index[40].timestamp()
        with patch('ai.auto_evaluation.build_features', side_effect=lambda df, btc_df=None: df):
            rows = prospective_rows({s: frame for s in ('BTC/USDT', 'ETH/USDT', 'SOL/USDT')}, '1h', created)
        self.assertEqual(len(rows), 3 * 96)
        self.assertEqual(rows.index.min(), frame.index[40])
        self.assertEqual(rows.index.max(), frame.index[135])

    def test_unmatured_labels_and_discontinuous_history_cannot_enter_gate(self):
        frame = self.dataset().iloc[:55]
        created = frame.index[40].timestamp()
        with patch('ai.auto_evaluation.build_features', side_effect=lambda df, btc_df=None: df):
            rows = prospective_rows({s: frame for s in ('BTC/USDT', 'ETH/USDT', 'SOL/USDT')}, '1h', created)
        self.assertTrue(rows.empty)
        broken = self.dataset().drop(self.dataset().index[25])
        with self.assertRaises(ValueError):
            prospective_rows({'BTC/USDT': broken}, '1h', created)
