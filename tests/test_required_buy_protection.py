"""Protected buy contract: fake transport, temporary persistence, no exchange calls."""
import asyncio
import importlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from fastapi import HTTPException
from pydantic import ValidationError
from execution.risk_manager import AdvancedRiskManager
from storage.trade_ledger import TradeLedger


class RequiredProtectionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        with patch('execution.risk_manager.AdvancedRiskManager', return_value=SimpleNamespace()), patch(
                'notifications.telegram_bot_handler.InteractiveTelegramBot', return_value=SimpleNamespace()):
            self.server = importlib.import_module('api.server')
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.ledger = TradeLedger(Path(self.temp.name) / 'ledger.db')
        self.manager = AdvancedRiskManager(Path(self.temp.name) / 'guard.json')
        self.manager.ensure_started = Mock()
        self.plan = dict(reference_entry=100., stop_loss=95., take_profit_1=110.)

    def request(self, **changes):
        return self.server.ExecuteBuyRequest(**(dict(symbol='BTC', usdt_amount=20., confirmed=True,
                                                     protection=self.plan) | changes))

    def executor(self):
        return SimpleNamespace(buy_submitted=False, get_usdt_balance=AsyncMock(return_value=1000.),
                               execute_market_buy=AsyncMock(return_value=dict(status='filled', order_id='safe-one',
                               filled_qty=.2, avg_price=100., cost_usdt=20.)), close=AsyncMock())

    async def test_missing_null_nonfinite_and_invalid_levels_are_rejected_before_side_effects(self):
        invalid = [None, dict(self.plan, stop_loss=101), dict(self.plan, take_profit_1=99),
                   dict(self.plan, take_profit_2=109), dict(self.plan, stop_loss=1e-10),
                   dict(self.plan, reference_entry=float('nan')), dict(self.plan, risk_pct=float('inf'))]
        with patch.object(self.server, 'SpotTestnetExecutor') as executor, patch.object(self.server, 'TradeLedger') as ledger:
            with self.assertRaises(ValidationError):
                self.server.ExecuteBuyRequest(symbol='BTC', usdt_amount=20, confirmed=True)
            for plan in invalid:
                with self.subTest(plan=plan), self.assertRaises(ValidationError):
                    self.request(protection=plan)
        executor.assert_not_called()
        ledger.assert_not_called()

    async def test_disabled_guard_rejects_before_reserving_or_constructing_executor(self):
        self.manager.guard_enabled = False
        with patch.object(self.server, '_risk_manager', self.manager), patch.object(self.server, 'TradeLedger', return_value=self.ledger), patch.object(self.server, 'SpotTestnetExecutor') as executor:
            with self.assertRaises(HTTPException):
                await self.server.execute_testnet_buy(self.request())
        executor.assert_not_called()
        self.assertEqual(self.ledger.guard_alerts(), [])

    async def test_unsafe_balance_or_allocation_never_submits(self):
        for balance, amount in [(float('nan'), 20), (0., 20), (100., 30), (1000., 251)]:
            executor = self.executor()
            executor.get_usdt_balance.return_value = balance
            with patch.object(self.server, '_risk_manager', self.manager), patch.object(self.server, 'TradeLedger', return_value=self.ledger), patch.object(self.server, 'SpotTestnetExecutor', return_value=executor):
                with self.assertRaises(HTTPException):
                    await self.server.execute_testnet_buy(self.request(usdt_amount=amount))
            executor.execute_market_buy.assert_not_awaited()
            self.assertEqual(self.ledger.guard_alerts(), [])

    async def test_concurrent_same_symbol_cannot_submit_twice(self):
        entered, release = asyncio.Event(), asyncio.Event()
        executor = self.executor()
        async def submit(**kwargs):
            kwargs['validate_price'](100.)
            executor.buy_submitted = True
            entered.set()
            await release.wait()
            return dict(status='filled', order_id='one', filled_qty=.2, avg_price=100., cost_usdt=20.)
        executor.execute_market_buy.side_effect = submit
        with patch.object(self.server, '_risk_manager', self.manager), patch.object(self.server, 'TradeLedger', return_value=self.ledger), patch.object(self.server, 'SpotTestnetExecutor', return_value=executor):
            task = asyncio.create_task(self.server.execute_testnet_buy(self.request()))
            await asyncio.wait_for(entered.wait(), 2)
            try:
                with self.assertRaises(HTTPException):
                    await self.server.execute_testnet_buy(self.request())
            finally:
                release.set()
                result = await task
        executor.execute_market_buy.assert_awaited_once()
        self.assertEqual(result['protection_status'], 'registered')

    async def test_cancelled_submission_retains_plan_and_reservation_across_restart(self):
        entered = asyncio.Event()
        executor = self.executor()
        async def submit(**kwargs):
            executor.buy_submitted = True
            entered.set()
            await asyncio.Event().wait()
        executor.execute_market_buy.side_effect = submit
        with patch.object(self.server, '_risk_manager', self.manager), patch.object(self.server, 'TradeLedger', return_value=self.ledger), patch.object(self.server, 'SpotTestnetExecutor', return_value=executor):
            task = asyncio.create_task(self.server.execute_testnet_buy(self.request()))
            await asyncio.wait_for(entered.wait(), 2)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        reopened = TradeLedger(self.ledger.db_path)
        alert, = reopened.guard_alerts()
        self.assertEqual(alert['reason'], 'reconciliation_required')
        saved = json.loads(alert['buy_plan_json'])
        self.assertEqual(saved['protection']['stop_loss'], 95.)
        self.assertEqual(saved['usdt_amount'], 20.)
        with self.assertRaises(ValueError):
            reopened.capture_entry('BTC/USDT', None, reserve=True)
        self.assertEqual(reopened.get_summary()['trades'], [])
