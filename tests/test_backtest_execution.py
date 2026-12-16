import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from backtest.engine import SpotBacktestEngine
from execution.paper_trial import PaperTrial


def history(count=201):
    return pd.DataFrame(dict(open=100., high=101., low=99., close=100., atr_14=1.,
                             ema_20=99., ema_50=98., rsi_14=55., volume_ratio=1.1,
                             macd_hist=range(count)),
                        index=pd.date_range('2025-01-01', periods=count, freq='15min', tz='UTC'))


def run(frame, **kwargs):
    engine = SpotBacktestEngine(initial_capital=25., trade_amount_usdt=10., **kwargs)
    return engine.run('BTC/USDT', '15m', frame, prepared_features=frame, sl_mult=2., tp_mult=4.)


class BacktestExecutionTests(unittest.TestCase):
    def test_paper_parity_flat_book(self):
        frame = history()
        frame.loc[frame.index[-1], 'high'] = 104.
        trade, = run(frame).trades
        with tempfile.TemporaryDirectory() as tmp:
            wallet = PaperTrial(Path(tmp) / 'trial.db')
            wallet.configure(True, True, False)
            report = dict(symbol='BTC/USDT', signal='BUY', model_loaded=True,
                          trade_advisory=dict(action='BUY_NOW', target_price=100.),
                          expert_filters=dict(anti_top_blocked=False,
                                              mtf_consensus=dict(complete=True, mtf_consensus_pct=65.)),
                          candles=[dict(timestamp=datetime.now(timezone.utc).timestamp()*1000 - 960000)],
                          entry_price=100., stop_loss=98., take_profit_1=104., take_profit_2=106.,
                          ai_confidence=75., ai_threshold=65.)
            wallet.consider(report, dict(bids=[[99.99, 2]], asks=[[100., 2]]),
                            dict(active=True, spot=True), lambda q: q)
            wallet.mark_position('BTC/USDT', dict(bids=[[104., 2]], asks=[[104.01, 2]]))
            actual, = wallet.snapshot()['trades']
            for name in ('cost', 'quantity', 'entry_price', 'exit_price', 'total_fees', 'total_slippage_cost'):
                self.assertAlmostEqual(getattr(trade, name), actual[name])
            self.assertAlmostEqual(trade.pnl_usdt, actual['pnl'])

    def test_drift_and_unprofitable_net_reward_block_entry(self):
        frame = history()
        frame.loc[frame.index[-1], 'open'] = 100.31
        self.assertFalse(run(frame).trades)
        frame = history()
        frame['atr_14'] = .2
        self.assertFalse(run(frame).trades)

    def test_risk_cap_and_stop_first_with_both_levels_hit(self):
        frame = history()
        frame['atr_14'] = 2.
        frame.loc[frame.index[-1], ['high', 'low']] = [110., 95.]
        result = run(frame)
        trade, = result.trades
        self.assertLess(trade.cost, 10.)
        self.assertAlmostEqual(trade.planned_risk, .25)
        self.assertAlmostEqual(trade.pnl_usdt, -.25)
        self.assertAlmostEqual(result.equity_curve[-1]['equity'], 24.75)

    def test_gap_is_realized_at_open_and_stops_new_entries_until_utc_reset(self):
        frame = history(289)
        frame.loc[frame.index[201], ['open', 'low']] = [90., 90.]
        first, second = run(frame).trades
        self.assertAlmostEqual(first.exit_price, 90 * .9995)
        self.assertLess(first.pnl_usdt, -.75)
        self.assertEqual(second.entry_time, frame.index[288])

    def test_no_cost_override_reconciles(self):
        trade, = run(history(), fee_rate=0., slippage_bps=0.).trades
        self.assertEqual((trade.total_fees, trade.total_slippage_cost, trade.pnl_usdt), (0., 0., 0.))
