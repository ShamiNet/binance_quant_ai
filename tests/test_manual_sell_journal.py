import importlib
import asyncio
import copy
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, AsyncMock, Mock
from pydantic import ValidationError
from execution.manual_sell import ManualSellService, ManualSellUncertain
from execution.risk_manager import AdvancedRiskManager
from execution.testnet_executor import confirmed_sell_fill
from storage.trade_ledger import TradeLedger


class ManualSellContractTests(unittest.TestCase):
    def test_sell_requires_a_stable_request_id_before_side_effects(self):
        with patch('execution.risk_manager.AdvancedRiskManager',return_value=SimpleNamespace()), patch(
                'notifications.telegram_bot_handler.InteractiveTelegramBot',return_value=SimpleNamespace()):
            server=importlib.import_module('api.server')
        with self.assertRaises(ValidationError):
            server.ExecuteSellRequest(symbol='BTC',quantity=1,confirmed=True)


class ManualSellJournalTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.ledger=TradeLedger(self.root/'ledger.db')
        self.manager=AdvancedRiskManager(self.root/'guard.json')
        self.identity='a'*32
        self.fill=confirmed_sell_fill(dict(id='sale1',status='closed',filled=.4,average=110,cost=44,
            fee=dict(currency='USDT',cost=.044)),'BTC/USDT')
        self.executor=SimpleNamespace(sell_submitted=False,close=AsyncMock(),
            get_portfolio_holdings=AsyncMock(return_value=dict(holdings=[
                dict(symbol='BTC/USDT',free_qty=1.,current_price=100.)])),
            execute_market_sell=AsyncMock(),lookup_sell=AsyncMock(return_value=self.fill))
        async def submit(**kwargs):
            self.executor.sell_submitted=True
            self.assertEqual(kwargs['client_order_id'],'ers'+self.identity)
            self.assertEqual(self.ledger.manual_sell(self.identity)['phase'],'prepared')
            return self.fill
        self.executor.execute_market_sell.side_effect=submit
        self.factory=Mock(return_value=self.executor)
        self.service=ManualSellService(self.ledger,self.manager,self.factory)

    def guarded(self):
        self.manager.register_position('BTC/USDT',1.,100.,95.,120.,break_even_enabled=False,trailing_stop_enabled=False,
            entry_cost_usdt=100.1,entry_cost_verified=True)

    async def timeout(self,**kwargs):
        self.executor.sell_submitted=True
        raise TimeoutError('mock unknown order')

    async def test_partial_guarded_sell_preserves_remaining_protection_and_replay_is_idempotent(self):
        self.guarded()
        result=await self.service.execute('BTC/USDT',.4,self.identity)
        self.assertEqual(result['settlement_status'],'recorded')
        self.assertAlmostEqual(self.manager.positions['BTC/USDT']['quantity'],.6)
        self.assertEqual(self.manager.positions['BTC/USDT']['stop_loss'],95.)
        self.assertEqual(await self.service.execute('BTC/USDT',.4,self.identity),result)
        self.executor.execute_market_sell.assert_awaited_once()
        self.assertEqual(len(self.ledger.get_summary()['trades']),1)

    async def test_unprotected_holdings_are_booked_once_without_invented_acquisition_profit(self):
        await self.service.execute('BTC/USDT',.4,self.identity)
        reopened=ManualSellService(TradeLedger(self.ledger.db_path),self.manager,self.factory)
        await reopened.execute('BTC/USDT',.4,self.identity)
        trades=self.ledger.get_summary()['trades']
        self.assertEqual(len(trades),1)
        self.assertIsNone(trades[0]['realized_pnl_usdt'])
        self.executor.execute_market_sell.assert_awaited_once()

    async def test_timeout_restart_reconciles_existing_sale_without_reselling(self):
        self.guarded();self.executor.execute_market_sell.side_effect=self.timeout
        with self.assertRaises(ManualSellUncertain):await self.service.execute('BTC/USDT',.4,self.identity)
        self.assertEqual(self.ledger.manual_sell(self.identity)['phase'],'uncertain')
        reopened=AdvancedRiskManager(self.root/'guard.json')
        service=ManualSellService(TradeLedger(self.ledger.db_path),reopened,self.factory)
        result=await service.reconcile(self.identity)
        self.assertEqual(result['settlement_status'],'recorded')
        self.assertAlmostEqual(reopened.positions['BTC/USDT']['quantity'],.6)
        self.executor.lookup_sell.assert_awaited_once_with('BTC/USDT','ers'+self.identity)
        self.executor.execute_market_sell.assert_awaited_once()

    async def test_unknown_sale_blocks_buy_and_second_sale_until_reconciled(self):
        self.executor.execute_market_sell.side_effect=self.timeout
        with self.assertRaises(ManualSellUncertain):await self.service.execute('BTC/USDT',.4,self.identity)
        with self.assertRaises(ValueError):self.ledger.capture_entry('ETH/USDT',None,reserve=True)
        with self.assertRaises(ValueError):await self.service.execute('BTC/USDT',.4,'b'*32)
        self.executor.lookup_sell.side_effect=TimeoutError('mock lookup unavailable')
        with self.assertRaises(TimeoutError):await self.service.reconcile(self.identity)
        self.assertEqual(self.ledger.manual_sell(self.identity)['phase'],'uncertain')
        self.executor.execute_market_sell.assert_awaited_once()

    async def test_receipt_survives_booking_failure_without_another_exchange_request(self):
        with patch.object(self.ledger,'book_unprotected_manual_sell',side_effect=sqlite3.OperationalError('mock disk')):
            with self.assertRaises(ManualSellUncertain):await self.service.execute('BTC/USDT',.4,self.identity)
        self.assertIsNotNone(self.ledger.manual_sell(self.identity)['receipt'])
        self.executor.lookup_sell.side_effect=AssertionError('Receipt already persisted')
        await self.service.reconcile(self.identity)
        self.executor.lookup_sell.assert_not_called()
        self.executor.execute_market_sell.assert_awaited_once()

    async def test_guard_persistence_failure_after_partial_booking_never_double_debits(self):
        self.guarded();real_save=self.manager._save_state;calls=0
        def save():
            nonlocal calls
            calls+=1
            return False if calls==3 else real_save()
        with patch.object(self.manager,'_save_state',side_effect=save),self.assertRaises(ManualSellUncertain):
            await self.service.execute('BTC/USDT',.4,self.identity)
        self.assertEqual(self.manager.positions['BTC/USDT']['quantity'],1)
        reopened=AdvancedRiskManager(self.root/'guard.json')
        service=ManualSellService(TradeLedger(self.ledger.db_path),reopened,self.factory)
        await service.reconcile(self.identity)
        self.assertAlmostEqual(reopened.positions['BTC/USDT']['quantity'],.6)
        self.assertEqual(len(self.ledger.get_summary()['trades']),1)
        self.executor.execute_market_sell.assert_awaited_once()

    async def test_same_id_with_changed_quantity_never_submits_again(self):
        await self.service.execute('BTC/USDT',.4,self.identity)
        with self.assertRaises(ValueError):await self.service.execute('BTC/USDT',.5,self.identity)
        self.executor.execute_market_sell.assert_awaited_once()

    async def test_empty_terminal_sale_restores_original_guard_before_unlocking(self):
        self.guarded();self.executor.execute_market_sell.side_effect=self.timeout
        with self.assertRaises(ManualSellUncertain):await self.service.execute('BTC/USDT',.4,self.identity)
        self.executor.lookup_sell.return_value=dict(status='confirmed_empty',order_id='empty')
        self.assertEqual((await self.service.reconcile(self.identity))['status'],'confirmed_empty')
        self.assertEqual(self.manager.positions['BTC/USDT']['status'],'ACTIVE')
        self.assertEqual(self.manager.positions['BTC/USDT']['quantity'],1)
        self.assertEqual(self.ledger.get_summary()['trades'],[])

    async def test_out_of_balance_request_never_creates_reservation_or_order(self):
        with self.assertRaises(ValueError):await self.service.execute('BTC/USDT',2.,self.identity)
        self.executor.execute_market_sell.assert_not_called()
        self.assertIsNone(self.ledger.manual_sell(self.identity))

    async def test_partial_guard_reactivation_can_resume_after_last_save_failure(self):
        self.guarded();real_save=self.manager._save_state;calls=0
        def save():
            nonlocal calls
            calls+=1
            return False if calls==4 else real_save()
        with patch.object(self.manager,'_save_state',side_effect=save),self.assertRaises(ManualSellUncertain):
            await self.service.execute('BTC/USDT',.4,self.identity)
        self.assertEqual(self.ledger.manual_sell(self.identity)['phase'],'resolved')
        reopened=AdvancedRiskManager(self.root/'guard.json')
        self.assertEqual(reopened.positions['BTC/USDT']['status'],'CLOSURE_REVIEW')
        service=ManualSellService(TradeLedger(self.ledger.db_path),reopened,self.factory)
        await service.reconcile(self.identity)
        self.assertEqual(reopened.positions['BTC/USDT']['status'],'ACTIVE')
        self.assertAlmostEqual(reopened.positions['BTC/USDT']['quantity'],.6)
        self.executor.execute_market_sell.assert_awaited_once()

    async def test_concurrent_replay_of_same_request_submits_once(self):
        entered,release=asyncio.Event(),asyncio.Event()
        async def submit(**kwargs):
            self.executor.sell_submitted=True;entered.set()
            await release.wait()
            return self.fill
        self.executor.execute_market_sell.side_effect=submit
        first=asyncio.create_task(self.service.execute('BTC/USDT',.4,self.identity))
        await asyncio.wait_for(entered.wait(),2)
        second=asyncio.create_task(self.service.execute('BTC/USDT',.4,self.identity))
        release.set()
        results=await asyncio.gather(first,second)
        self.assertEqual(results[0],results[1])
        self.executor.execute_market_sell.assert_awaited_once()

    async def test_manual_review_cannot_be_removed_or_reconciled_through_guard_endpoint(self):
        self.guarded();self.executor.execute_market_sell.side_effect=self.timeout
        with self.assertRaises(ManualSellUncertain):await self.service.execute('BTC/USDT',.4,self.identity)
        with self.assertRaises(ValueError):self.manager.remove_position('BTC/USDT')
        with self.assertRaises(ValueError):await self.manager.reconcile_close('BTC/USDT')
        alert,=self.ledger.manual_sell_alerts()
        self.assertEqual(alert['request_id'],self.identity)
        self.assertTrue(self.ledger.manual_sell_pending('BTC/USDT'))
