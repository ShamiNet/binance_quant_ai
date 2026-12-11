import json
import unittest
import numpy as np
import pandas as pd
from analysis.swing_indicators import money_flow_index, anchored_vwap
from analysis.spot_swing_strategy import evaluate


def candles(count=240, freq='1d'):
    index = pd.date_range('2024-01-01', periods=count, freq=freq, tz='UTC')
    price = np.arange(count, dtype=float) + 50
    return pd.DataFrame(dict(open=price, high=price+1, low=price-1, close=price, volume=np.ones(count)*10), index=index)


class SwingTests(unittest.TestCase):
    def test_mfi_positive_negative_flat_and_empty_volume(self):
        frame = candles()
        self.assertEqual(money_flow_index(frame).iloc[-1], 50+50)
        reverse = frame.copy()
        reverse[['high','low','close']] = reverse[['high','low','close']].iloc[::-1].to_numpy()
        self.assertEqual(money_flow_index(reverse).iloc[-1], 0)
        frame[['high','low','close']] = 50
        self.assertEqual(money_flow_index(frame).iloc[-1], 50)
        frame['volume'] = 0
        self.assertTrue(pd.isna(money_flow_index(frame).iloc[-1]))
        self.assertTrue(money_flow_index(frame).iloc[:14].isna().all())

    def test_week_and_month_anchor_are_utc_and_not_daily_reset(self):
        frame = candles(24, '4h')
        weekly = anchored_vwap(frame, 'week')
        self.assertGreater(weekly.iloc[7], frame.close.iloc[0])
        self.assertLess(weekly.iloc[7], frame.close.iloc[7])
        monthly = anchored_vwap(candles(40), 'month')
        self.assertEqual(monthly.iloc[31], candles(40).close.iloc[31])

    def test_future_and_unclosed_daily_candles_cannot_change_decision(self):
        daily = candles(240)
        intraday = candles(1440, '4h')
        now = daily.index[-1] + pd.Timedelta(hours=12)
        first = evaluate(intraday, daily, now)
        changed = daily.copy()
        changed.loc[changed.index >= now.floor('1d'), 'close'] *= 9
        self.assertEqual(first, evaluate(intraday, changed, now))
        self.assertLessEqual(pd.Timestamp(first['provenance']['daily_closed_at']), now)
        self.assertNotIn('probability', first)
        json.dumps(first, allow_nan=False)

    def test_insufficient_history_fails_closed(self):
        result = evaluate(candles(30,'4h'), candles(30), pd.Timestamp('2025-01-01',tz='UTC'))
        self.assertEqual(result['action'], 'WAIT')
        self.assertIn('insufficient_history', result['reasons'])
