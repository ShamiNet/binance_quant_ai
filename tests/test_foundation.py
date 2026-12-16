import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from ai.predictor import SpotAIPredictor
from backtest.engine import SpotBacktestEngine


def candles(count=204):
    frame = pd.DataFrame(index=pd.date_range('2026-11-10', periods=count, freq='h'))
    for key, value in dict(open=101., high=102., low=100.5, close=101.,
                           atr_14=2., ema_50=95., ema_20=98., rsi_14=50.,
                           volume_ratio=1.2).items():
        frame[key] = value
    frame['macd_hist'] = np.arange(count) + 1.
    return frame


class FoundationTests(unittest.TestCase):
    def run_frame(self, frame, **kwargs):
        kwargs.setdefault('slippage_bps', 0.)
        with patch('backtest.engine.add_technical_indicators', return_value=frame):
            return SpotBacktestEngine(initial_capital=505., trade_amount_usdt=101.,
                                      fee_rate=0., **kwargs).run('BTC/USDT', '1h', frame)

    def test_batch_prediction_is_bound_and_preserves_invalid_row_alignment(self):
        predictor = SpotAIPredictor.__new__(SpotAIPredictor)
        predictor.feature_columns = ['x']
        predictor.ensemble_models = {}
        predictor.legacy_model = SimpleNamespace(
            predict_proba=lambda rows: np.tile([0.25, 0.75], (len(rows), 1)))
        result = predictor.predict_batch_probabilities(pd.DataFrame({'x': [1., np.nan, 2.]}))
        np.testing.assert_equal(result, [75., 0., 75.])

    def test_stop_is_checked_on_entry_bar(self):
        frame = candles(201)
        frame.iloc[-1, frame.columns.get_loc('low')] = 95.
        report = self.run_frame(frame)
        self.assertIn('SL', report.trades[0].exit_reason)
        self.assertAlmostEqual(report.trades[0].exit_price, 98.2)

    def test_ambiguous_intrabar_stop_and_target_use_conservative_stop(self):
        frame = candles(201)
        frame.iloc[-1, frame.columns.get_loc('low')] = 95.
        frame.iloc[-1, frame.columns.get_loc('high')] = 111.
        report = self.run_frame(frame)
        self.assertAlmostEqual(report.trades[0].exit_price, 98.2)

    def test_fee_is_charged_on_entry_and_exit(self):
        frame = candles(201)
        with patch('backtest.engine.add_technical_indicators', return_value=frame):
            report = SpotBacktestEngine(initial_capital=505., trade_amount_usdt=101.,
                                        fee_rate=1e-3, slippage_bps=0.).run('BTC/USDT', '1h', frame)
        self.assertEqual(report.final_capital, 504.8)
        trade = report.trades[0]
        # The 101 USDT budget includes the opening fee. Both fills are at 101.
        expected_qty = 101. / (101. * 1.001)
        expected_fees = 2 * expected_qty * 101. * .001
        self.assertAlmostEqual(trade.quantity, expected_qty)
        self.assertAlmostEqual(trade.cost, 101.)
        self.assertAlmostEqual(trade.total_fees, expected_fees)
        self.assertAlmostEqual(trade.pnl_usdt, -expected_fees)

    def test_exit_cannot_reenter_at_the_same_bars_open(self):
        frame = candles(202)
        frame.iloc[-1, frame.columns.get_loc('low')] = 95.
        report = self.run_frame(frame)
        self.assertEqual(len(report.trades), 1)

    def test_floating_loss_contributes_to_drawdown(self):
        frame = candles(201)
        frame.iloc[-1, frame.columns.get_loc('close')] = 99.
        frame.iloc[-1, frame.columns.get_loc('low')] = 98.5
        report = self.run_frame(frame)
        self.assertGreater(report.max_drawdown_pct, 0.3)

    def test_slippage_reduces_final_capital(self):
        frame = candles(201)
        exact = self.run_frame(frame)
        slipped = self.run_frame(frame, slippage_bps=5.)
        self.assertLess(slipped.final_capital, exact.final_capital)

    def test_missing_requested_model_fails_closed(self):
        frame = candles(201)
        with patch('backtest.engine.build_features', return_value=frame):
            with self.assertRaises(ValueError):
                SpotBacktestEngine().run('BTC/USDT', '1h', frame,
                                        predictor=SimpleNamespace(is_ready=False))

    def test_nonfinite_price_is_rejected(self):
        frame = candles(201)
        frame.iloc[-1, frame.columns.get_loc('open')] = np.nan
        with self.assertRaises(ValueError):
            self.run_frame(frame)


if __name__ == '__main__':
    unittest.main()
