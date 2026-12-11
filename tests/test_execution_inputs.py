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
