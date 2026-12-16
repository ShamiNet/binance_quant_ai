"""Restart, partial fill, timeout and query-only recovery; all IO is fake or temporary."""
import importlib
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from fastapi import HTTPException
from execution.risk_manager import AdvancedRiskManager
from execution.testnet_executor import SpotTestnetExecutor, confirmed_buy_fill
from storage.trade_ledger import TradeLedger


class ReconciliationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        with patch('execution.risk_manager.AdvancedRiskManager', return_value=SimpleNamespace()), patch(
                'notifications.telegram_bot_handler.InteractiveTelegramBot', return_value=SimpleNamespace()):
            self.server = importlib.import_module('api.server')
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        self.ledger = TradeLedger(self.path/'ledger.db')
        self.manager = AdvancedRiskManager(self.path/'guards.json')
        self.manager.ensure_started = Mock()
        self.plan = dict(reference_entry=100., stop_loss=95., take_profit_1=110.)
        self.audit = self.ledger.capture_entry('BTC/USDT', None, reserve=True,
            buy_plan=dict(protection=self.plan, usdt_amount=20., timeframe=None))
        self.req = self.server.ReconcileBuyRequest(entry_audit_id=self.audit)
        self.fill = dict(status='filled', side='BUY', symbol='BTC/USDT', order_id='order-one',
                         filled_qty=.1998, gross_filled_qty=.2, avg_price=100., cost_usdt=20.02,
                         fees=[dict(currency='BTC', cost=.0002),dict(currency='USDT',cost=.02)])
        self.executor = SimpleNamespace(lookup_buy=AsyncMock(return_value=self.fill),
            execute_market_buy=AsyncMock(side_effect=AssertionError('Recovery must never buy')), close=AsyncMock())

    async def reconcile(self):
        with patch.object(self.server,'TradeLedger',return_value=TradeLedger(self.ledger.db_path)), patch.object(
                self.server,'_risk_manager',self.manager), patch.object(self.server,'SpotTestnetExecutor',return_value=self.executor):
            return await self.server.reconcile_testnet_buy(self.req)

    async def test_timeout_restart_lookup_restores_partial_net_quantity_once(self):
        self.ledger.flag_uncertain(self.audit)
        self.assertEqual(self.ledger.buy_recovery(self.audit)['plan']['client_order_id'], 'erq'+self.audit)
        first = await self.reconcile()
        self.assertEqual(first['protection_status'], 'registered')
        restarted = AdvancedRiskManager(self.path/'guards.json')
        self.assertEqual(restarted.positions['BTC/USDT']['quantity'], .1998)
        self.assertEqual(restarted.positions['BTC/USDT']['order_id'], 'order-one')
        self.assertEqual((await self.reconcile())['status'],'already_resolved')
        self.executor.lookup_buy.assert_awaited_once_with('BTC/USDT','erq'+self.audit)
        self.executor.execute_market_buy.assert_not_called()
        self.assertEqual(len(self.ledger.get_summary()['trades']),1)

    async def test_unknown_order_or_open_partial_retains_reservation(self):
        self.executor.lookup_buy.side_effect = TimeoutError('mock timeout')
        with self.assertRaises(HTTPException): await self.reconcile()
        self.assertTrue(self.ledger.buy_recovery(self.audit)['reserved'])
        self.assertEqual(self.ledger.get_summary()['trades'],[])
        self.executor.execute_market_buy.assert_not_called()

    async def test_proven_empty_terminal_order_releases_without_fictitious_trade(self):
        self.executor.lookup_buy.return_value=dict(status='confirmed_empty',order_id='empty')
        self.assertEqual((await self.reconcile())['status'],'confirmed_empty')
        self.assertEqual(self.ledger.guard_alerts(),[])
        self.assertEqual(self.ledger.get_summary()['trades'],[])

    async def test_saved_receipt_recovers_without_exchange_lookup_after_disk_failure(self):
        self.ledger.preserve_buy_receipt(self.audit,self.fill)
        self.executor.lookup_buy.side_effect=AssertionError('Receipt already persisted')
        self.assertEqual((await self.reconcile())['protection_status'],'registered')
        self.executor.lookup_buy.assert_not_called()
        self.executor.execute_market_buy.assert_not_called()

    async def test_failed_guard_audit_can_resume_exact_guard_without_rebuy(self):
        with patch.object(TradeLedger,'record_protection',side_effect=sqlite3.OperationalError('mock disk')):
            result=await self.reconcile()
        self.assertEqual(result['protection_audit_status'],'recording_failed')
        self.assertTrue(self.ledger.guard_alerts())
        self.assertEqual((await self.reconcile())['protection_audit_status'],'recorded')
        self.assertEqual(self.ledger.guard_alerts(),[])
        self.assertEqual(len(self.ledger.get_summary()['trades']),1)

    async def test_conflicting_existing_guard_is_never_overwritten(self):
        self.manager.register_position('BTC/USDT',1,100,90,120)
        with self.assertRaises(HTTPException): await self.reconcile()
        self.assertEqual(self.manager.positions['BTC/USDT']['quantity'],1)
        self.assertTrue(self.ledger.guard_alerts())


class LookupEvidenceTests(unittest.IsolatedAsyncioTestCase):
    def executor(self,**changes):
        self.client='erq'+'a'*32
        order=dict(id='one',clientOrderId=self.client,symbol='BTC/USDT',side='buy',status='canceled',filled=.2)
        order.update(changes)
        self.exchange=SimpleNamespace(load_markets=AsyncMock(), markets={'BTC/USDT':{'spot':True}},
            fetch_order=AsyncMock(return_value=order),fetch_order_trades=AsyncMock(return_value=[
                dict(order='one',symbol='BTC/USDT',side='buy',amount=.2,cost=20.,fee=dict(currency='BTC',cost=.0002))]),
            create_market_buy_order=AsyncMock(side_effect=AssertionError('Unexpected submission')))
        executor=SpotTestnetExecutor.__new__(SpotTestnetExecutor)
        executor.exchange=self.exchange
        return executor

    async def test_terminal_partial_requires_matching_trades_and_commission(self):
        executor=self.executor()
        result=await executor.lookup_buy('BTC/USDT',self.client)
        self.assertAlmostEqual(result['filled_qty'],.1998)
        self.exchange.fetch_order.assert_awaited_once_with(None,'BTC/USDT',{'origClientOrderId':self.client})
        self.exchange.create_market_buy_order.assert_not_called()

    async def test_open_mismatched_and_incomplete_evidence_cannot_be_finalized(self):
        for change in [dict(status='open'),dict(clientOrderId='wrong'),dict(side='sell'),dict(filled=float('nan'))]:
            executor=self.executor(**change)
            with self.subTest(change=change),self.assertRaises(RuntimeError):
                await executor.lookup_buy('BTC/USDT',self.client)
        executor=self.executor()
        self.exchange.fetch_order_trades.return_value[0]['amount']=.1
        with self.assertRaises(RuntimeError): await executor.lookup_buy('BTC/USDT',self.client)

    def test_invalid_or_unvalued_commission_is_not_ignored(self):
        for fee in [dict(currency='BNB',cost=.01),dict(currency='BTC',cost=-.1),dict(currency='USDT',cost=float('nan'))]:
            with self.subTest(fee=fee),self.assertRaises(RuntimeError):
                confirmed_buy_fill(dict(id='x',status='closed',filled=1,cost=100,average=100,fees=[fee]),'BTC/USDT')
