import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock
from execution.testnet_executor import SpotTestnetExecutor


class ExecutionInputTests(unittest.IsolatedAsyncioTestCase):
    def executor(self, market=None):
        instance = SpotTestnetExecutor.__new__(SpotTestnetExecutor)
        instance.exchange = SimpleNamespace(
            load_markets=AsyncMock(side_effect=AssertionError('Network path reached')),
            markets={'BTC/USDT': market or {'spot': True}})
        return instance

    async def test_derivative_symbols_are_rejected_before_network(self):
        executor = self.executor()
        with self.assertRaises(ValueError):
            await executor.execute_market_buy('BTC/USDT:USDT', 101., confirmed=True)
        with self.assertRaises(ValueError):
            await executor.execute_market_sell('BTC/USDT:USDT', 1., confirmed=True)

    async def test_nonfinite_amount_or_quantity_never_reaches_network(self):
        executor = self.executor()
        with self.assertRaises(ValueError):
            await executor.execute_market_buy('BTC/USDT', float('inf'), confirmed=True)
        with self.assertRaises(ValueError):
            await executor.execute_market_sell('BTC/USDT', float('nan'), confirmed=True)

    async def test_market_metadata_must_confirm_spot(self):
        executor = self.executor({'spot': False})
        executor.exchange.load_markets = AsyncMock(return_value=None)
        with self.assertRaises(ValueError):
            await executor.execute_market_buy('BTC/USDT', 101., confirmed=True)

    async def test_sell_notification_failure_does_not_hide_fill(self):
        executor = self.executor()
        executor.exchange.load_markets = AsyncMock()
        executor.exchange.amount_to_precision = lambda symbol, qty: str(qty)
        executor.exchange.fetch_ticker = AsyncMock(return_value={'last': 59.1})
        executor.exchange.create_market_sell_order = AsyncMock(return_value={
            'id': 'sell-a', 'status': 'closed', 'filled': 2., 'average': 59.2, 'cost': 118.4,
            'fee': {'currency': 'USDT', 'cost': 0.}})
        executor.notifier = SimpleNamespace(send_text=AsyncMock(side_effect=RuntimeError('mock notification')))
        result = await executor.execute_market_sell('BTC/USDT', 2., confirmed=True)
        self.assertEqual(result['avg_price'], 59.2)
        self.assertEqual(result['received_usdt'], 118.4)

    async def test_unconfirmed_sell_fill_never_uses_requested_quantity(self):
        executor = self.executor()
        executor.exchange.load_markets = AsyncMock()
        executor.exchange.amount_to_precision = lambda symbol, qty: str(qty)
        executor.exchange.fetch_ticker = AsyncMock(return_value={'last': 59.1})
        executor.exchange.create_market_sell_order = AsyncMock(return_value={'id': 'unknown', 'filled': 0})
        with self.assertRaises(RuntimeError):
            await executor.execute_market_sell('BTC/USDT', 2., confirmed=True)

    async def test_open_partial_sell_requires_reconciliation_before_any_retry(self):
        executor = self.executor()
        executor.exchange.load_markets = AsyncMock()
        executor.exchange.amount_to_precision = lambda symbol, qty: str(qty)
        executor.exchange.fetch_ticker = AsyncMock(return_value={'last': 59.1})
        executor.exchange.create_market_sell_order = AsyncMock(return_value={
            'id': 'open-a', 'status': 'open', 'filled': 1., 'average': 59.2, 'cost': 59.2})
        with self.assertRaises(RuntimeError):
            await executor.execute_market_sell('BTC/USDT', 2., confirmed=True)

    async def test_buy_requires_evidence_and_deducts_commissions_once(self):
        executor = self.executor()
        exchange = executor.exchange
        exchange.load_markets = AsyncMock()
        exchange.fetch_ticker = AsyncMock(return_value={'last': 100.})
        exchange.amount_to_precision = lambda symbol, qty: str(qty)
        exchange.create_market_buy_order = AsyncMock(side_effect=[
            dict(status='closed', id='zero', filled=0),
            dict(status='closed', id='ok', filled=1., cost=100.,
                 fee=dict(currency='BTC', cost=.001),
                 fees=[dict(currency='BTC', cost=.001), dict(currency='USDT', cost=.04)])])
        executor.notifier = AsyncMock()
        with self.assertRaises(RuntimeError):
            await executor.execute_market_buy('BTC/USDT', 100, True)
        result = await executor.execute_market_buy('BTC/USDT', 100, True)
        self.assertAlmostEqual(result['filled_qty'], .999)
        self.assertAlmostEqual(result['cost_usdt'], 100.04)
        self.assertEqual(result['avg_price'], 100.)
