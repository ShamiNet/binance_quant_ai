from datetime import datetime, timezone
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from api.paper_trial_routes import fresh_book


class LiveBookTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_book_provenance_and_stale_rejection(self):
        client = SimpleNamespace(exchange=SimpleNamespace(fetch_order_book=AsyncMock(
            return_value={'bids': [[99.99, 2]], 'asks': [[100., 2]]})))
        result = await fresh_book(client, 'BTC/USDT')
        self.assertEqual(result['source'], 'binance_spot_mainnet')
        self.assertTrue(result['received_at'])
        client.exchange.fetch_order_book.return_value['timestamp'] = (
            datetime.now(timezone.utc).timestamp() - 60) * 1e3
        with self.assertRaises(ValueError):
            await fresh_book(client, 'BTC/USDT')

    async def test_slow_response_is_not_a_valid_execution_quote(self):
        client = SimpleNamespace(exchange=SimpleNamespace(fetch_order_book=AsyncMock(
            return_value={'bids': [[99.99, 2]], 'asks': [[100., 2]]})))
        with patch('api.paper_trial_routes.time.monotonic', side_effect=[1., 17.]):
            with self.assertRaises(ValueError):
                await fresh_book(client, 'BTC/USDT')
