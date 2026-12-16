import unittest
from unittest.mock import AsyncMock

import pandas as pd

from analysis.coin_inspector import CoinInspector
from analysis.quant_filters import QuantExpertFilters


def candles(tf, count=65):
    duration = pd.Timedelta(tf.replace("m", "min"))
    end = pd.Timestamp.now(tz="UTC").floor(duration)
    index = pd.date_range(end=end, periods=count, freq=duration)
    return pd.DataFrame({
        "timestamp": index.as_unit("ms").asi8,
        "open": 100., "high": 102., "low": 99.,
        "close": [100. + i / 100 for i in range(count)],
        "volume": 10.,
    })


class MTFSafetyTests(unittest.IsolatedAsyncioTestCase):
    async def test_closed_frames_and_missing_frame(self):
        inspector = CoinInspector.__new__(CoinInspector)
        inspector._mtf_cache = {}
        inspector._mtf_cache_ttl = 8.
        async def fetch(symbol, timeframe, limit):
            if timeframe == "4h":
                raise RuntimeError("unavailable")
            return candles(timeframe)
        inspector._raw_fetch_ohlcv = AsyncMock(side_effect=fetch)
        frames = await inspector._fetch_mtf_frames("BTC/USDT", "15m", candles("15m"))
        self.assertEqual(set(frames), {"1m", "15m", "1h"})
        for tf, frame in frames.items():
            duration = pd.Timedelta(tf.replace("m", "min"))
            last = pd.to_datetime(frame["timestamp"].iloc[-1], unit="ms", utc=True)
            self.assertLessEqual(last + duration, pd.Timestamp.now(tz="UTC"))
        result = QuantExpertFilters().evaluate_mtf_consensus(frames)
        self.assertFalse(result["complete"])
        self.assertEqual(result["missing_frames"], ["4h"])

    async def test_all_frames_complete(self):
        inspector = CoinInspector.__new__(CoinInspector)
        inspector._mtf_cache = {}
        inspector._mtf_cache_ttl = 8.
        async def fetch(symbol, timeframe, limit):
            return candles(timeframe)
        inspector._raw_fetch_ohlcv = AsyncMock(side_effect=fetch)
        frames = await inspector._fetch_mtf_frames("BTC/USDT", "15m", candles("15m"))
        result = QuantExpertFilters().evaluate_mtf_consensus(frames)
        self.assertTrue(result["complete"])
        self.assertEqual(result["missing_frames"], [])
