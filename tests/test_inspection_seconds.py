import unittest
from unittest.mock import AsyncMock, patch
import pandas as pd
from analysis.coin_inspector import CoinInspector
from analysis.inspection_prediction import indexed_candles
from backtest.history import closed_history


class InspectionSecondsTests(unittest.IsolatedAsyncioTestCase):
    async def test_resampled_timestamps_and_open_candle(self):
        start = 1800000000000
        rows = [[start + i * 1000, 100, 101, 99, 100, 1] for i in range(31)]
        for tf in ('1s', '5s', '15s', '30s'):
            with self.subTest(tf=tf):
                inspector = CoinInspector.__new__(CoinInspector)
                inspector._raw_fetch_ohlcv = AsyncMock(side_effect=[rows, []])
                frame = await inspector._fetch_ohlcv_df('BTC/USDT', tf)
                self.assertEqual(frame.timestamp.iloc[-1], start + 30000)
                now = pd.Timestamp(start + 30500, unit='ms', tz='UTC')
                with patch('backtest.history.pd.Timestamp') as clock:
                    clock.now.return_value = now
                    closed = closed_history(indexed_candles(frame), tf)
                self.assertEqual(len(closed), len(frame) - 1)
