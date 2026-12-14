import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from execution.risk_manager import AdvancedRiskManager
from storage.trade_ledger import TradeLedger


class GuardCloseTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.manager = AdvancedRiskManager(str(self.root / 'guard.json'))
        self.manager.ledger = TradeLedger(self.root / 'ledger.db')
        self.manager.register_position('SOL/USDT', 16.474, 58.26, 49.23714286, 70.26714286)
        self.exchange = MagicMock()
        self.exchange.close = AsyncMock()
        self.exchange.fetch_ticker = AsyncMock()
        self.sale = AsyncMock(return_value={'status': 'executed', 'side': 'SELL',
            'exchange_status': 'closed',
            'symbol': 'SOL/USDT', 'order_id': 'order-a', 'filled_qty': 16.474,
            'avg_price': 59.2, 'received_usdt': 975.2608})
        self.sell_patch = patch.object(self.manager, '_execute_spot_sell_safe', self.sale)
        self.sell_patch.start()
        self.addCleanup(self.sell_patch.stop)

    async def tick(self, price):
        self.exchange.fetch_ticker.return_value = {'last': price}
        with patch('execution.risk_manager.ccxt_async.binance', return_value=self.exchange):
            await self.manager.evaluate_once()

    async def test_small_gain_does_not_arm_a_loss_making_trailing_stop(self):
        await self.tick(58.5)
        position = self.manager.get_status()['positions'][0]
        self.assertEqual(position['stop_loss'], 49.23714286)
        self.exchange.set_sandbox_mode.assert_called_once_with(True)

    async def test_close_uses_fill_and_keeps_peak_and_stop_history_in_ledger(self):
        await self.tick(60.)
        await self.tick(59.1)
        closed = self.manager.get_status()['recent_logs'][-1]
        self.assertEqual(closed['exit_price'], 59.2)
        self.assertEqual(closed['trigger_price'], 59.1)
        self.assertEqual(closed['pnl_usdt'], 15.49)
        self.assertEqual(closed['highest_price'], 60.)
        self.assertEqual(closed['stop_history'][-1]['new_stop'], 59.28)
        trades = self.manager.ledger.get_summary()['trades']
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0]['side'], 'SELL')
        self.assertEqual(trades[0]['realized_pnl_usdt'], 15.49)
        self.assertEqual(trades[0]['guard_close']['highest_price'], 60.)
        reopened = AdvancedRiskManager(str(self.root / 'guard.json'))
        self.assertEqual(reopened.get_status()['recent_logs'][-1]['highest_price'], 60.)

    async def test_bookkeeping_failure_never_resubmits_a_filled_sell(self):
        await self.tick(60.)
        with patch.object(self.manager.ledger, 'record_guard_close', side_effect=OSError('mock disk issue')):
            await self.tick(59.1)
        self.assertEqual(self.manager.positions['SOL/USDT']['status'], 'CLOSING')
        await self.tick(58.9)
        self.sale.assert_awaited_once()
        self.assertEqual(len(self.manager.ledger.get_summary()['trades']), 1)
        self.assertEqual(self.manager.get_status()['active_count'], 0)

    async def test_partial_fill_keeps_only_unsold_quantity_under_guard(self):
        self.sale.return_value = dict(self.sale.return_value, filled_qty=6., received_usdt=355.2)
        await self.tick(60.)
        await self.tick(59.1)
        self.assertAlmostEqual(self.manager.positions['SOL/USDT']['quantity'], 10.474)
        self.assertEqual(self.manager.ledger.get_summary()['trades'][0]['quantity'], 6.)

    async def test_ambiguous_exchange_error_blocks_automatic_sell_retry(self):
        self.sale.side_effect = TimeoutError('unknown exchange result')
        await self.tick(60.)
        await self.tick(59.1)
        await self.tick(58.9)
        self.sale.assert_awaited_once()
        self.assertEqual(self.manager.positions['SOL/USDT']['status'], 'CLOSURE_REVIEW')

    async def test_trailing_stop_never_moves_down_and_history_survives_restart(self):
        await self.tick(60.)
        await self.tick(59.8)
        reopened = AdvancedRiskManager(str(self.root / 'guard.json'))
        position = reopened.get_status()['positions'][0]
        self.assertEqual(position['highest_price'], 60.)
        self.assertEqual(position['stop_loss'], 59.28)
        self.assertEqual(len(position['stop_history']), 2)

    async def test_repeated_fill_bookkeeping_is_idempotent(self):
        await self.tick(60.)
        await self.tick(59.1)
        snapshot = self.manager.get_status()['recent_logs'][-1]
        self.manager.ledger.record_guard_close(snapshot)
        self.assertEqual(len(self.manager.ledger.get_summary()['trades']), 1)

    async def test_old_log_uses_recorded_fill_without_inventing_peak(self):
        from execution.guard_close import confirmed_close_snapshot
        old = dict(symbol='SOL/USDT', entry_price=58.26, exit_price=57.79,
                   pnl_usdt=-7.74, quantity=16.474, reason='TRAILING_SL',
                   order_result=dict(self.sale.return_value, avg_price=57.86, received_usdt=953.19))
        corrected = confirmed_close_snapshot(old)
        self.assertEqual(corrected['exit_price'], 57.86)
        self.assertEqual(corrected['pnl_usdt'], -6.59)
        self.assertIsNone(corrected['highest_price'])
        self.manager.ledger.record_guard_close(corrected)
        self.assertEqual(self.manager.ledger.get_summary()['trades'][0]['price'], 57.86)

    async def test_cleanup_error_after_fill_does_not_hide_the_sell(self):
        self.sell_patch.stop()
        executor = MagicMock()
        executor.execute_market_sell = AsyncMock(return_value=self.sale.return_value)
        executor.close = AsyncMock(side_effect=RuntimeError('mock cleanup'))
        with patch('execution.risk_manager.SpotTestnetExecutor', return_value=executor):
            await self.tick(60.)
            await self.tick(59.1)
        self.assertEqual(len(self.manager.ledger.get_summary()['trades']), 1)
        self.assertEqual(self.manager.get_status()['active_count'], 0)

    async def test_concurrent_checks_submit_one_sell_only(self):
        import asyncio
        await self.tick(60.)
        self.exchange.fetch_ticker.return_value = {'last': 59.1}
        with patch('execution.risk_manager.ccxt_async.binance', return_value=self.exchange):
            await asyncio.gather(self.manager.evaluate_once(), self.manager.evaluate_once())
        self.sale.assert_awaited_once()

    async def test_unwritable_guard_state_blocks_sell_submission(self):
        await self.tick(60.)
        with patch.object(self.manager, '_save_state', return_value=False):
            await self.tick(59.1)
        self.sale.assert_not_awaited()
