import copy
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from execution.paper_trial import PaperTrial


class PaperTrialTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'trial.db'
        self.trial = PaperTrial(self.path)
        self.trial.configure(True, True, False)
        self.book = {'bids': [[99.99, 2]], 'asks': [[100., 2]]}
        self.market = dict(active=True, spot=True, limits={'cost': {'min': 5}})
        self.report = dict(symbol='BTC/USDT', signal='BUY', model_loaded=True,
            trade_advisory={'action': 'BUY_NOW', 'target_price': 100.}, expert_filters={'anti_top_blocked': False},
            candles=[{'timestamp': datetime.now(timezone.utc).timestamp() * 1e3 - 16 * 60 * 1e3}],
            entry_price=100., stop_loss=98., take_profit_1=104., take_profit_2=106.,
            ai_confidence=75., ai_threshold=65.)

    def consider(self):
        return self.trial.consider(self.report, self.book, self.market, lambda q: f'{q:.6f}')

    def test_virtual_entry_cost_risk_and_persistence(self):
        self.consider()
        pos = self.trial.state['position']
        self.assertIsNotNone(pos)
        self.assertLessEqual(pos['cost'], 10.)
        self.assertAlmostEqual(self.trial.state['cash'] + pos['cost'], 25.)
        self.assertLessEqual(self.trial.state['candidates']['BTC/USDT']['risk'], .25)
        self.trial.save()
        self.assertEqual(PaperTrial(self.path).state['position'], pos)

    def test_early_alert_never_opens_and_deduplicates(self):
        self.report['trade_advisory']['action'] = 'BUY_ZONE_READY'
        self.assertEqual(len(self.consider()), 1)
        self.assertEqual(self.consider(), [])
        self.assertIsNone(self.trial.state['position'])

    def test_alert_only_never_opens(self):
        self.trial.configure(True, False, False)
        self.consider()
        self.assertIsNone(self.trial.state['position'])

    def test_far_watch_zone_does_not_send_approaching_alert(self):
        self.report['trade_advisory'] = {'action': 'WAIT_BUY_PULLBACK', 'target_price': 90.}
        self.assertEqual(self.consider(), [])
        self.assertEqual(self.trial.state['candidates']['BTC/USDT']['status'], 'waiting')

    def test_blocks_stale_or_unconfirmed_model(self):
        for change in ({'model_loaded': False}, {'signal': 'BOTTOM'},
                       {'candles': [{'timestamp': 1}]},
                       {'candles': [{'timestamp': datetime.now(timezone.utc).timestamp() * 1e3}]}):
            with self.subTest(change=change):
                report = copy.deepcopy(self.report)
                report.update(change)
                self.trial.consider(report, self.book, self.market, lambda q: q)
                self.assertIsNone(self.trial.state['position'])

    def test_blocks_spread_minimum_depth_and_cost(self):
        cases = [({'bids': [[99., 2]], 'asks': [[100., 2]]}, self.market),
                 (self.book, dict(active=True, spot=True, limits={'cost': {'min': 15}})),
                 ({'bids': [[99.99, 2]], 'asks': [[100., 1e-6]]}, self.market)]
        for book, market in cases:
            with self.subTest(book=book, market=market):
                self.trial.consider(self.report, book, market, lambda q: q)
                self.assertIsNone(self.trial.state['position'])
                self.assertTrue(self.trial.state['candidates']['BTC/USDT']['block_reason'])

    def test_close_at_stop_includes_gap_fees_and_no_reentry(self):
        self.consider()
        self.trial.mark_position('BTC/USDT', {'bids': [[97., 2]], 'asks': [[97.01, 2]]})
        self.assertIsNone(self.trial.state['position'])
        trade = self.trial.state['trades'][0]
        self.assertLess(trade['exit_price'], 97.)
        self.assertLess(trade['pnl'], 0.)
        self.assertAlmostEqual(self.trial.state['cash'], 25. + trade['pnl'])
        self.consider()
        self.assertIsNone(self.trial.state['position'])

    def test_target_closes_entire_position(self):
        self.consider()
        self.trial.mark_position('BTC/USDT', {'bids': [[104., 2]], 'asks': [[104.01, 2]]})
        self.assertIsNone(self.trial.state['position'])
        self.assertGreater(self.trial.state['trades'][0]['pnl'], 0.)

    def test_single_position_and_cannot_abandon_monitoring(self):
        self.consider()
        cash = self.trial.state['cash']
        self.report['symbol'] = 'ETH/USDT'
        self.consider()
        self.assertEqual(self.trial.state['cash'], cash)
        with self.assertRaises(ValueError):
            self.trial.configure(False, False, False)
        self.trial.configure(True, False, False)
        self.assertIsNotNone(self.trial.state['position'])

    def test_daily_loss_blocks_new_entry(self):
        self.trial.state['daily_pnl'] = -.75
        self.consider()
        self.assertIsNone(self.trial.state['position'])

    def test_rejects_nonfinite_book(self):
        with self.assertRaises(ValueError):
            self.trial.quote({'bids': [[float('nan'), 1]], 'asks': [[100., 1]]})


if __name__ == '__main__':
    unittest.main()
