import json
import unittest
from types import SimpleNamespace
from backtest.metrics import performance_summary, profit_factor


class PerformanceReportingTests(unittest.TestCase):
    def trade(self,pnl,risk=1.):
        return SimpleNamespace(pnl_usdt=pnl,total_fees=.1,total_slippage_cost=.05,planned_risk=risk)

    def test_no_trades_no_losses_and_flat_curve_are_not_fabricated_ratios(self):
        report=performance_summary([],[dict(equity=25),dict(equity=25),dict(equity=25)],'5m')
        for field in ('profit_factor','expectancy_usdt','win_rate_pct','sortino_ratio','sharpe_ratio'):
            self.assertIsNone(report[field])
        self.assertEqual(report['sample_status'],'limited_sample')
        self.assertIsNone(profit_factor([]))
        self.assertIsNone(profit_factor([self.trade(1)]))
        self.assertEqual(performance_summary([self.trade(1)])['profit_factor_status'],'no_losses')
        json.dumps(report,allow_nan=False)

    def test_net_expectancy_risk_multiple_and_costs_use_all_closed_trades(self):
        trades=[self.trade(2,2),self.trade(-1,1),self.trade(0,1)]
        report=performance_summary(trades)
        self.assertEqual(report['net_profit_usdt'],1)
        self.assertEqual(report['profit_factor'],2)
        self.assertAlmostEqual(report['win_rate_pct'],100/3)
        self.assertAlmostEqual(report['expectancy_usdt'],1/3)
        self.assertEqual(report['average_win_loss_ratio'],2)
        self.assertEqual(report['realized_r_multiple'],0)
        self.assertAlmostEqual(report['total_fees'],.3)
        self.assertAlmostEqual(report['total_slippage_cost'],.15)
        self.assertIsNone(report['max_drawdown_pct'])

    def test_sortino_and_drawdown_are_computed_on_marked_equity(self):
        report=performance_summary([self.trade(1)], [dict(equity=v) for v in (100,110,99,108)], '1d')
        self.assertAlmostEqual(report['max_drawdown_pct'],10)
        self.assertGreater(report['sortino_ratio'],0)
        self.assertTrue(report['equity_history_available'])

    def test_paper_retained_history_does_not_invent_full_drawdown(self):
        report=performance_summary([dict(pnl=-.1,total_fees=.02,total_slippage_cost=.01,risk=.25)])
        self.assertEqual(report['profit_factor'],0)
        self.assertIsNone(report['sortino_ratio'])
        self.assertIsNone(report['max_drawdown_pct'])
        self.assertFalse(report['equity_history_available'])
