import unittest
import pandas as pd
import numpy as np
from tests.test_spot_swing import candles
from backtest.strategy_comparison import compare, _technical_signals
from analysis.indicators import add_technical_indicators
from backtest.simulation import simulate


class ComparisonTests(unittest.TestCase):
    def test_baseline_matches_existing_simulator_and_window(self):
        h = candles(15*int(1e2), '4h')
        rng = np.random.default_rng(42)
        price = 50 + np.cumsum(rng.normal(.03,.4,len(h)))
        h['open'] = price
        h['close'] = price + rng.normal(0,.1,len(h))
        h['high'] = h[['open','close']].max(axis=1)+.3
        h['low'] = h[['open','close']].min(axis=1)-.3
        h['volume'] = rng.uniform(10,30,len(h))
        d = candles(260)
        start, end = h.index[-120], h.index[-1]+pd.Timedelta('4h')
        result = compare(h,d,start,end)
        enriched = add_technical_indicators(h).iloc[-320:].copy()
        enriched.attrs['symbol'] = 'BTC/USDT'
        capital,trades,_ = simulate(enriched,1050.,250.,1e-3,5.,2.,3.,None,42.)
        baseline = result['reports']['current_technical_only']
        self.assertEqual(baseline['final_capital'],capital)
        self.assertEqual(baseline['trade_count'],len(trades))
        self.assertGreater(len(trades),0)
        self.assertEqual(result['bars'],120)

    def test_risk_guards_and_nonfinite_rejection(self):
        from analysis.spot_swing_strategy import position_plan
        self.assertIsNone(position_plan(10.,6.,1050.))
        with self.assertRaises(ValueError):
            position_plan(float('nan'),1.,1050.)
        plan = position_plan(50.,2.,1050.)
        self.assertLessEqual(plan['quantity']*(4+plan['estimated_roundtrip_cost_per_unit']),plan['risk_budget'])
