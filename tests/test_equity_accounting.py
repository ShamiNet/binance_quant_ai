import unittest
from datetime import datetime
from types import SimpleNamespace
import pandas as pd
from backtest.history import closed_history
from backtest.metrics import portfolio_metrics


def report(initial, final, points):
    return SimpleNamespace(initial_capital=initial, final_capital=final, trades=[],
                           equity_curve=[{'time': time, 'equity': value} for time, value in points])


class EquityAccountingTests(unittest.TestCase):
    def test_different_timestamps_align_by_time_and_keep_cash_before_first_point(self):
        reports = [report(250., 240., [(datetime(2026, 11, 10, 1), 250.),
                                      (datetime(2026, 11, 10, 3), 240.)]),
                   report(250., 275., [(datetime(2026, 11, 10, 2), 250.),
                                      (datetime(2026, 11, 10, 4), 275.)])]
        metrics = portfolio_metrics(reports, 555., '1h')
        self.assertEqual([p['equity'] for p in metrics['equity_curve']], [555., 555., 545., 570.])
        self.assertEqual(metrics['final_capital'], 570.)
        self.assertEqual(metrics['unallocated_cash'], 55.)
        self.assertAlmostEqual(metrics['max_drawdown_pct'], 1.8)

    def test_candle_in_progress_is_excluded(self):
        now = pd.Timestamp.now(tz='UTC')
        frame = pd.DataFrame({'close': [101., 102.]},
                             index=pd.DatetimeIndex([now - pd.Timedelta(hours=2), now]))
        result = closed_history(frame, '1h')
        self.assertEqual(result['close'].tolist(), [101.])
