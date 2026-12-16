import tempfile
import unittest
from pathlib import Path
from execution.costs import FEE, SLIPPAGE
from execution.guard_close import confirmed_close_snapshot, finalize_guard_close
from execution.risk_manager import AdvancedRiskManager
from execution.testnet_executor import confirmed_buy_fill, confirmed_sell_fill
from storage.trade_ledger import TradeLedger


class VerifiedGuardCostTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.manager=AdvancedRiskManager(self.root/'guards.json')
        self.manager.ledger=TradeLedger(self.root/'ledger.db')
        self.buy=confirmed_buy_fill(dict(id='buy',status='closed',filled=1,cost=100,average=100,
            fees=[dict(currency='BTC',cost=.002),dict(currency='USDT',cost=.1)]),'BTC/USDT')

    def test_break_even_covers_actual_base_and_quote_acquisition_cost(self):
        unit=self.buy['cost_usdt']/self.buy['filled_qty']
        stop=self.manager._estimated_break_even(100,unit)
        proceeds=stop*(1-SLIPPAGE)*(1-FEE)*self.buy['filled_qty']
        self.assertGreaterEqual(proceeds,self.buy['cost_usdt'])
        self.assertLess(proceeds-self.buy['cost_usdt'],1e-7)
        self.assertGreater(stop,self.manager._estimated_break_even(100))

    def test_pnl_uses_net_acquisition_quantity_cost_and_net_sale_once(self):
        position=self.manager.register_position('BTC/USDT',.998,100,95,110,
            entry_cost_usdt=100.1,entry_cost_verified=True)
        position=self.manager.positions['BTC/USDT']
        sale=confirmed_sell_fill(dict(id='sale',status='closed',filled=.998,cost=100.798,
            average=101.,fee=dict(currency='USDT',cost=.100798)),'BTC/USDT')
        position['pending_close']=dict(reason='target',trigger_price=101.,order_result=sale)
        snapshot=finalize_guard_close(self.manager,'BTC/USDT',position)
        expected=100.798-.100798-100.1
        self.assertAlmostEqual(snapshot['net_pnl_usdt'],expected)
        self.assertEqual(snapshot['pnl_basis'],'net_verified_costs')
        self.assertAlmostEqual(confirmed_close_snapshot(snapshot)['net_pnl_usdt'],expected)
        self.assertEqual(self.manager.ledger.get_summary()['trades'][0]['realized_pnl_usdt'],round(expected,2))
        with self.manager.ledger._connect() as conn:
            self.assertEqual(conn.execute('SELECT realized_pnl_usdt FROM executed_trades').fetchone()[0],round(expected,4))
        self.manager.ledger.record_guard_close(snapshot)
        self.assertEqual(len(self.manager.ledger.get_summary()['trades']),1)

    def test_partial_sale_allocates_only_sold_share_of_entry_cost(self):
        position=self.manager.register_position('BTC/USDT',.998,100,95,110,
            entry_cost_usdt=100.1,entry_cost_verified=True)
        position=self.manager.positions['BTC/USDT']
        sale=confirmed_sell_fill(dict(id='partial',status='canceled',filled=.4,cost=40.4,
            average=101.,fee=dict(currency='USDT',cost=.0404)),'BTC/USDT')
        position['pending_close']=dict(reason='target',trigger_price=101.,order_result=sale)
        snapshot=finalize_guard_close(self.manager,'BTC/USDT',position)
        self.assertAlmostEqual(snapshot['net_pnl_usdt'],40.3596-.4*(100.1/.998))
        self.assertAlmostEqual(self.manager.positions['BTC/USDT']['quantity'],.598)
        self.assertAlmostEqual(self.manager.positions['BTC/USDT']['entry_unit_cost_usdt'],100.1/.998)

    def test_legacy_or_unverified_cost_is_never_labelled_verified_net_profit(self):
        old=dict(entry_price=100,quantity=1,order_result=dict(status='executed',side='SELL',
            avg_price=101,filled_qty=1,received_usdt=101))
        self.assertIsNone(confirmed_close_snapshot(old)['net_pnl_usdt'])
        self.assertEqual(confirmed_close_snapshot(old)['pnl_basis'],'guard_entry_before_fees')

    def test_missing_buy_commission_cannot_create_verified_cost(self):
        with self.assertRaises(RuntimeError):
            confirmed_buy_fill(dict(id='x',status='closed',filled=1,cost=100,average=100),'BTC/USDT')
