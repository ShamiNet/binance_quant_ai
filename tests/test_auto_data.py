import unittest
from ai.auto_data import fetch_history


class AutoDataTests(unittest.IsolatedAsyncioTestCase):
    async def test_pagination_moves_forward_and_deduplicates(self):
        class Exchange:
            async def fetch_ohlcv(self, symbol, timeframe, since, limit):
                return [[since + i * 60 * 10**3, 1, 2, 1, 2, 3] for i in range(limit)]
        frame = await fetch_history(Exchange(), 'BTC/USDT', '1m', 10**6, 12 * 10**2)
        self.assertEqual(len(frame), 12 * 10**2)
        self.assertTrue(frame.index.is_unique)
        self.assertTrue(frame.index.to_series().diff().iloc[1:].eq(__import__('pandas').Timedelta(minutes=1)).all())

    async def test_nonadvancing_exchange_response_is_rejected(self):
        class Exchange:
            async def fetch_ohlcv(self, *args, **kwargs):
                return [[0, 1, 2, 1, 2, 3]]
        with self.assertRaises(ValueError):
            await fetch_history(Exchange(), 'BTC/USDT', '1m', 10**6, 25)
