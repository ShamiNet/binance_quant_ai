import unittest
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock
import pandas as pd
from analysis.scanner import SpotMarketScanner, SpotSignal


class ScannerMTFTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.client = MagicMock()
        self.scanner = SpotMarketScanner(self.client)
        self.signal = SpotSignal("BTC/USDT", "15m", datetime.now(timezone.utc),
                                 100., 98., 104., 106., 2., 4., 55., 1.2, 75., [])

    def frame(self, tf):
        duration = pd.Timedelta(tf.replace("m", "min"))
        index = pd.date_range(end=pd.Timestamp.now(tz="UTC").floor(duration),
                              periods=65, freq=duration)
        return pd.DataFrame({"close": [100. + i for i in range(65)]}, index=index)

    async def test_complete_bullish_frames_pass(self):
        async def fetch(symbol, timeframe, limit):
            return self.frame(timeframe)
        self.client.fetch_historical_ohlcv = AsyncMock(side_effect=fetch)
        result = await self.scanner._verify_mtf(self.signal, self.frame("15m"))
        self.assertIsNotNone(result)
        self.assertEqual(self.client.fetch_historical_ohlcv.await_count, 3)

    async def test_missing_frame_blocks_candidate(self):
        async def fetch(symbol, timeframe, limit):
            if timeframe == "4h":
                raise RuntimeError("unavailable")
            return self.frame(timeframe)
        self.client.fetch_historical_ohlcv = AsyncMock(side_effect=fetch)
        self.assertIsNone(await self.scanner._verify_mtf(self.signal, self.frame("15m")))


    async def test_invalid_order_books_block_candidate(self):
        exchange = MagicMock()
        for book in ({}, {"bids": [[99, 1]], "asks": []},
                     {"bids": [[101, 1]], "asks": [[100, 1]]},
                     {"bids": [[99, float("nan")]], "asks": [[100, 1]]}):
            with self.subTest(book=book):
                exchange.fetch_order_book = AsyncMock(return_value=book)
                self.assertIsNone(await self.scanner._verify_order_book_liquidity(
                    exchange, self.signal, self.frame("15m")))
        exchange.fetch_order_book = AsyncMock(side_effect=RuntimeError("timeout"))
        self.assertIsNone(await self.scanner._verify_order_book_liquidity(
            exchange, self.signal, self.frame("15m")))

    async def test_valid_order_book_passes(self):
        exchange = MagicMock()
        exchange.fetch_order_book = AsyncMock(return_value={
            "bids": [[99.99, 2]], "asks": [[100., 2]]})
        self.scanner.expert_filters.analyze_order_book_and_delta = MagicMock(return_value={
            "flow_bias": "BALANCED", "imbalance_pct": 0.,
            "flow_label_ar": "balanced", "bid_ask_ratio": 1.})
        self.assertIsNotNone(await self.scanner._verify_order_book_liquidity(
            exchange, self.signal, self.frame("15m")))
