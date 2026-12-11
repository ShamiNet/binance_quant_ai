import unittest
import threading
from unittest.mock import patch
import pandas as pd

from api.backtest_routes import PortfolioBacktestRequest, run_portfolio_backtest
from backtest.engine import SpotBacktestEngine
from test_foundation import candles


class MarketData:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def fetch_extended_ohlcv(self, symbol, **kwargs):
        if symbol == 'BAD/USDT':
            raise RuntimeError('Unavailable market')
        return candles(204)


class PortfolioTests(unittest.IsolatedAsyncioTestCase):
    async def run_request(self, symbols):
        request = PortfolioBacktestRequest(symbols=symbols, initial_capital=505.,
                                           trade_amount_usdt=101., use_ai_filter=False)
        with patch('api.backtest_routes.BinanceDataClient', return_value=MarketData()), \
             patch('backtest.engine.add_technical_indicators', side_effect=lambda df: df):
            return await run_portfolio_backtest(request)

    async def test_unavailable_symbol_retains_cash_allocation(self):
        result = await self.run_request(['BTC/USDT', 'BAD/USDT'])
        self.assertGreater(result['final_capital'], 504.)
        self.assertEqual(result['unallocated_cash'], 252.5)
        self.assertEqual(result['skipped_symbols'], ['BAD/USDT'])

    async def test_duplicate_symbol_is_not_counted_as_another_allocation(self):
        single = await self.run_request(['BTC/USDT'])
        repeated = await self.run_request(['BTC/USDT', 'btc'])
        self.assertEqual(single['final_capital'], repeated['final_capital'])
        self.assertEqual(len(repeated['per_symbol']), 1)

    async def test_curve_uses_unambiguous_full_timestamps(self):
        result = await self.run_request(['BTC/USDT'])
        timestamp = pd.Timestamp(result['equity_curve'][0]['time'])
        self.assertEqual(timestamp.year, 2026)
        self.assertEqual(result['metric_basis'], 'annualized_bar_equity')

    async def test_simulation_does_not_run_on_the_guard_event_loop(self):
        threads = []

        class ObservedEngine(SpotBacktestEngine):
            def run(self, *args, **kwargs):
                threads.append(threading.get_ident())
                return super().run(*args, **kwargs)

        with patch('api.backtest_routes.SpotBacktestEngine', ObservedEngine):
            await self.run_request(['BTC/USDT'])
        self.assertTrue(threads)
        self.assertNotEqual(threads[0], threading.get_ident())


if __name__ == '__main__':
    unittest.main()
