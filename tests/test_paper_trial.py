import copy
import math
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
            trade_advisory={'action': 'BUY_NOW', 'target_price': 100.}, expert_filters={'anti_top_blocked': False, 'mtf_consensus': {'complete': True, 'mtf_consensus_pct': 65.}},
            candles=[{'timestamp': datetime.now(timezone.utc).timestamp() * 1e3 - 16 * 60 * 1e3}],
            entry_price=100., stop_loss=98., take_profit_1=104., take_profit_2=106.,
            ai_confidence=75., ai_threshold=65.)

    def consider(self):
        return self.trial.consider(self.report, self.book, self.market, lambda q: math.floor(q * 1e6) / 1e6)

    def test_missing_or_invalid_mtf_blocks_entry(self):
        for consensus in (None, {}, {'mtf_consensus_pct': 90.},
                          {'complete': False, 'mtf_consensus_pct': 90.},
                          {'complete': True, 'mtf_consensus_pct': float('nan')},
                          {'complete': True, 'mtf_consensus_pct': 101.}):
            with self.subTest(consensus=consensus):
                self.report['expert_filters']['mtf_consensus'] = consensus
                self.consider()
                self.assertIsNone(self.trial.state['position'])
                self.assertEqual(self.trial.state['cash'], 25.)
                checks = self.trial.state['candidates']['BTC/USDT']['entry_checks']
                self.assertFalse(next(c for c in checks if c['code'] == 'mtf')['passed'])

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

    def test_round_trip_costs_reconcile_with_wallet_and_depth(self):
        self.book['asks'] = [[100., .02], [100.01, 2]]
        self.consider()
        pos = self.trial.state['position']
        self.assertGreater(pos['entry_price'], 100.01)
        self.assertGreater(pos['entry_depth_cost'], 0.)
        self.assertGreater(pos['entry_slippage_cost'], 0.)
        snap = self.trial.snapshot()
        self.assertAlmostEqual(snap['equity'] - 25., pos['unrealized_pnl'])
        self.trial.mark_position('BTC/USDT', {'bids': [[104., .02], [103.99, 2]], 'asks': [[104.01, 2]]})
        trade = self.trial.snapshot()['trades'][0]
        self.assertGreater(trade['exit_depth_cost'], 0.)
        self.assertAlmostEqual(trade['pnl'], trade['gross_pnl'] - trade['total_fees'])
        self.assertAlmostEqual(self.trial.state['cash'], 25. + trade['pnl'])
        self.assertTrue(trade['cost_breakdown_complete'])
        self.assertEqual(self.trial.snapshot()['settings']['market_source'], 'binance_spot_mainnet')

    def test_insufficient_exit_depth_does_not_debit_wallet(self):
        self.book['bids'] = [[99.99, 1e-6]]
        self.consider()
        self.assertIsNone(self.trial.state['position'])
        self.assertEqual(self.trial.state['cash'], 25.)
        self.assertTrue(self.trial.state['candidates']['BTC/USDT']['block_reason'])

    def test_weak_proximity_stays_visible_without_spamming_alerts(self):
        self.report['trade_advisory']['action'] = 'BUY_ZONE_READY'
        self.report['ai_confidence'] = 35.02
        self.report['ai_threshold'] = 41.43
        self.assertEqual(self.consider(), [])
        candidate = self.trial.state['candidates']['BTC/USDT']
        self.assertEqual(candidate['status'], 'approaching')
        self.assertFalse(candidate['alert_eligible'])
        self.assertFalse(next(c for c in candidate['entry_checks'] if c['code'] == 'confidence')['passed'])

    def test_above_threshold_reports_actual_remaining_gates(self):
        self.report.update(ai_confidence=41.99, ai_threshold=41.43, signal='HOLD')
        self.report['trade_advisory']['action'] = 'WAIT_BUY_PULLBACK'
        self.report['expert_filters']['mtf_consensus'] = {'complete': True, 'mtf_consensus_pct': 40.}
        events = self.consider()
        self.assertIsNone(self.trial.state['position'])
        checks = {c['code']: c for c in self.trial.state['candidates']['BTC/USDT']['entry_checks']}
        self.assertTrue(checks['confidence']['passed'])
        self.assertFalse(checks['advisory']['passed'])
        self.assertFalse(checks['mtf']['passed'])
        self.assertIn('انتظار ارتداد', events[0]['message'])
        self.assertIn('أقل من شرط المستشار', events[0]['message'])
        self.report['candles'][0]['timestamp'] += 1
        self.assertEqual(self.consider(), [])  # Cooldown survives a new quote/identity.

    def test_complete_signal_below_threshold_cannot_open(self):
        self.report.update(ai_confidence=35., ai_threshold=41.43)
        self.consider()
        self.assertIsNone(self.trial.state['position'])
        self.assertEqual(self.trial.state['cash'], 25.)

    def test_execution_block_is_in_notification_after_signal_passes(self):
        self.market['limits']['cost']['min'] = 15.
        events = self.consider()
        self.assertEqual(events[0]['kind'], 'blocked')
        self.assertIn('أقل من الحد الأدنى', events[0]['message'])
        self.assertIn('مانع التنفيذ', events[0]['message'])

    def test_legacy_trade_keeps_cash_and_reports_missing_breakdown(self):
        self.consider()
        for field in ('execution_model', 'entry_fee', 'entry_slippage_cost', 'entry_depth_cost'):
            self.trial.state['position'].pop(field, None)
        self.trial.mark_position('BTC/USDT', {'bids': [[104., 2]], 'asks': [[104.01, 2]]})
        cash = self.trial.state['cash']
        self.trial.save()
        result = PaperTrial(self.path).snapshot()
        self.assertEqual(result['cash'], cash)
        self.assertFalse(result['trades'][0]['cost_breakdown_complete'])
        self.assertAlmostEqual(result['trades'][0]['pnl'], result['trades'][0]['gross_pnl'] - result['trades'][0]['total_fees'])


if __name__ == '__main__':
    unittest.main()
