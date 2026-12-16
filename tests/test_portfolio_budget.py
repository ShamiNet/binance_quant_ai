import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from execution.portfolio_budget import validate_portfolio_budget
from storage.trade_ledger import TradeLedger


class PortfolioBudgetTests(unittest.TestCase):
    def test_existing_cost_and_risk_count_toward_account_caps(self):
        pos=dict(status='ACTIVE',quantity=2.,entry_price=100.,stop_loss=95.,
                 entry_unit_cost_usdt=100.1,last_price=100.)
        result=validate_portfolio_budget({'BTC':pos},800.,20.,100.,95.)
        self.assertGreater(result['allocation'],220.)
        with self.assertRaises(ValueError):
            validate_portfolio_budget({'BTC':pos},800.,60.,100.,95.)
        with self.assertRaises(ValueError):
            validate_portfolio_budget({'BTC':dict(pos,stop_loss=80.)},800.,20.,100.,95.)

    def test_unrealized_gains_do_not_raise_budget_and_losses_lower_equity(self):
        pos=dict(status='ACTIVE',quantity=2.,entry_price=100.,stop_loss=95.,last_price=100.)
        normal=validate_portfolio_budget({'BTC':pos},800.,20.,100.,95.)
        gain=validate_portfolio_budget({'BTC':dict(pos,last_price=200.)},800.,20.,100.,95.)
        loss=validate_portfolio_budget({'BTC':dict(pos,last_price=90.)},800.,20.,100.,95.)
        self.assertGreaterEqual(gain['conservative_equity'],normal['conservative_equity'])
        self.assertLessEqual(gain['conservative_equity'],1000.2)
        self.assertLess(loss['conservative_equity'],normal['conservative_equity'])

    def test_unknown_position_and_nonfinite_values_fail_closed(self):
        pos=dict(status='CLOSURE_REVIEW',quantity=1,entry_price=100,stop_loss=95)
        with self.assertRaises(ValueError):validate_portfolio_budget({'BTC':pos},1000.,20.,100.,95.)
        for value in (float('nan'),float('inf'),0.,-1.):
            with self.subTest(value=value),self.assertRaises(ValueError):
                validate_portfolio_budget({},value,20.,100.,95.)

    def test_different_symbols_cannot_reserve_same_account_concurrently(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'ledger.db'
            ledger=TradeLedger(path)
            barrier=Barrier(2)
            def reserve(symbol):
                barrier.wait(timeout=2)
                try:return ledger.capture_entry(symbol,None,reserve=True)
                except ValueError:return None
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures=[pool.submit(reserve,s) for s in ('BTC/USDT','ETH/USDT')]
                ids=[f.result(timeout=5) for f in futures]
            self.assertEqual(sum(v is not None for v in ids),1)
            self.assertEqual(len(TradeLedger(path).guard_alerts()),1)
            ledger.fail_entry(next(v for v in ids if v))
            self.assertIsNotNone(ledger.capture_entry('SOL/USDT',None,reserve=True))
