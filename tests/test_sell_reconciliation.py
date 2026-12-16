"""Guard recovery uses durable identity and read-only mock transport."""
import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from execution.risk_manager import AdvancedRiskManager
from execution.testnet_executor import SpotTestnetExecutor, confirmed_sell_fill
from storage.trade_ledger import TradeLedger


class SellRecoveryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.manager=AdvancedRiskManager(self.root/'guard.json')
        self.manager.ledger=TradeLedger(self.root/'ledger.db')
        self.manager.register_position('BTC/USDT',1,100,95,110,break_even_enabled=False,trailing_stop_enabled=False)
        self.quote=MagicMock()
        self.quote.fetch_ticker=AsyncMock(return_value={'last':94.})
        self.quote.close=AsyncMock()
        self.result=dict(status='executed',side='SELL',exchange_status='closed',symbol='BTC/USDT',
                         order_id='sell-one',filled_qty=1.,avg_price=94.,received_usdt=93.906,
                         costs_verified=True,fees=[dict(currency='USDT',cost=.094)])
        self.executor=SimpleNamespace(lookup_sell=AsyncMock(return_value=self.result),close=AsyncMock())

    async def uncertain_close(self):
        async def submit(symbol,quantity,identity):
            on_disk=AdvancedRiskManager(self.root/'guard.json').positions[symbol]
            self.assertEqual(on_disk['close_request']['client_order_id'],identity)
            self.assertEqual(on_disk['status'],'CLOSURE_REVIEW')
            raise TimeoutError('mock ambiguous sell')
        with patch.object(self.manager,'_execute_spot_sell_safe',side_effect=submit) as sell, patch(
                'execution.risk_manager.ccxt_async.binance',return_value=self.quote):
            await self.manager.evaluate_once()
            await self.manager.evaluate_once()
        sell.assert_awaited_once()
        reopened=AdvancedRiskManager(self.root/'guard.json')
        reopened.ledger=self.manager.ledger
        return reopened

    async def test_timeout_restart_queries_original_identity_without_reselling(self):
        reopened=await self.uncertain_close()
        identity=reopened.positions['BTC/USDT']['close_request']['client_order_id']
        with patch('execution.risk_manager.SpotTestnetExecutor',return_value=self.executor), patch.object(
                reopened,'_execute_spot_sell_safe',side_effect=AssertionError('Must never resell')):
            self.assertEqual((await reopened.reconcile_close('BTC'))['status'],'resolved')
            self.assertEqual((await reopened.reconcile_close('BTC'))['status'],'already_resolved')
        self.executor.lookup_sell.assert_awaited_once_with('BTC/USDT',identity)
        self.assertEqual(len(reopened.ledger.get_summary()['trades']),1)
        self.assertFalse(AdvancedRiskManager(self.root/'guard.json').positions)

    async def test_open_or_unknown_order_retains_guard_review(self):
        reopened=await self.uncertain_close()
        self.executor.lookup_sell.side_effect=RuntimeError('mock still open')
        with patch('execution.risk_manager.SpotTestnetExecutor',return_value=self.executor),self.assertRaises(RuntimeError):
            await reopened.reconcile_close('BTC')
        self.assertEqual(reopened.positions['BTC/USDT']['status'],'CLOSURE_REVIEW')
        self.assertEqual(reopened.ledger.get_summary()['trades'],[])

    async def test_proven_empty_result_rearms_guard_only_after_durable_save(self):
        reopened=await self.uncertain_close()
        self.executor.lookup_sell.return_value={'status':'confirmed_empty','order_id':'empty'}
        with patch('execution.risk_manager.SpotTestnetExecutor',return_value=self.executor),patch.object(
                reopened,'_save_state',return_value=False),self.assertRaises(RuntimeError):
            await reopened.reconcile_close('BTC')
        self.assertEqual(reopened.positions['BTC/USDT']['status'],'CLOSURE_REVIEW')
        with patch('execution.risk_manager.SpotTestnetExecutor',return_value=self.executor):
            self.assertEqual((await reopened.reconcile_close('BTC'))['status'],'confirmed_empty')
        self.assertEqual(reopened.positions['BTC/USDT']['status'],'ACTIVE')
        self.assertNotIn('close_request',reopened.positions['BTC/USDT'])

    async def test_partial_fill_disk_failure_and_restart_cannot_double_debit(self):
        reopened=await self.uncertain_close()
        self.executor.lookup_sell.return_value=dict(self.result,filled_qty=.4,received_usdt=37.5624)
        original_save=reopened._save_state
        saves=iter([True,False])
        def save():
            return original_save() if next(saves) else False
        with patch('execution.risk_manager.SpotTestnetExecutor',return_value=self.executor),patch.object(
                reopened,'_save_state',side_effect=save),self.assertRaises(RuntimeError):
            await reopened.reconcile_close('BTC')
        self.assertEqual(reopened.positions['BTC/USDT']['quantity'],1)
        self.assertIn('pending_close',reopened.positions['BTC/USDT'])
        restarted=AdvancedRiskManager(self.root/'guard.json')
        restarted.ledger=reopened.ledger
        with patch('execution.risk_manager.SpotTestnetExecutor',side_effect=AssertionError('Receipt is saved')):
            result=await restarted.reconcile_close('BTC')
        self.assertAlmostEqual(result['remaining_quantity'],.6)
        self.assertNotIn('close_request',restarted.positions['BTC/USDT'])
        self.assertEqual(len(restarted.ledger.get_summary()['trades']),1)

    async def test_legacy_review_without_identity_never_guesses_order(self):
        self.manager.positions['BTC/USDT']['status']='CLOSURE_REVIEW'
        with patch('execution.risk_manager.SpotTestnetExecutor',side_effect=AssertionError('No identity')),self.assertRaises(ValueError):
            await self.manager.reconcile_close('BTC')


class SellEvidenceTests(unittest.IsolatedAsyncioTestCase):
    def test_net_proceeds_and_unvalued_commission(self):
        order=dict(id='one',status='closed',filled=1,cost=100,average=100,
                   fees=[dict(currency='USDT',cost=.1)])
        self.assertAlmostEqual(confirmed_sell_fill(order,'BTC/USDT')['received_usdt'],99.9)
        for fees in [[],[dict(currency='BTC',cost=.01)],[dict(currency='BNB',cost=.01)],
                     [dict(currency='USDT',cost=-1)],[dict(currency='USDT',cost=float('nan'))]]:
            with self.subTest(fees=fees),self.assertRaises(RuntimeError):
                confirmed_sell_fill(dict(order,fees=fees),'BTC/USDT')

    async def test_lookup_partial_sell_uses_trade_commission_and_never_submits(self):
        identity='ers'+'a'*32
        exchange=SimpleNamespace(load_markets=AsyncMock(),markets={'BTC/USDT':{'spot':True}},
            fetch_order=AsyncMock(return_value=dict(id='one',status='canceled',filled=.5,
                clientOrderId=identity,symbol='BTC/USDT',side='sell')),
            fetch_order_trades=AsyncMock(return_value=[dict(order='one',symbol='BTC/USDT',side='sell',
                amount=.5,cost=50,fee=dict(currency='USDT',cost=.05))]),
            create_market_sell_order=AsyncMock(side_effect=AssertionError('No submission')))
        executor=SpotTestnetExecutor.__new__(SpotTestnetExecutor);executor.exchange=exchange
        result=await executor.lookup_sell('BTC/USDT',identity)
        self.assertEqual(result['filled_qty'],.5)
        self.assertEqual(result['received_usdt'],49.95)
        exchange.create_market_sell_order.assert_not_called()
