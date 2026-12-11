import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from pydantic import ValidationError


class StrategyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

    def store(self):
        from storage.strategy_store import StrategyStore
        return StrategyStore(Path(self.temp.name) / 'strategies.db')

    def params(self, **changes):
        from strategy.parameters import StrategyParams
        payload = dict(symbol='btc', timeframe='1h', min_ai_confidence=56.,
                       sl_mult=1.7, tp_mult=2.8)
        return StrategyParams(**(payload | changes))

    def test_revision_history_survives_reopen(self):
        store = self.store()
        first = store.save(self.params(), expected_revision=0)
        second = store.save(self.params(tp_mult=3.5), expected_revision=1)
        self.assertEqual((first['revision'], second['revision']), (1, 2))
        reopened = self.store()
        self.assertEqual(reopened.get('BTC/USDT', '1h')['tp_mult'], 3.5)
        self.assertEqual(len(reopened.history('btc', '1h')), 2)

    def test_stale_revision_cannot_overwrite_approved_settings(self):
        from storage.strategy_store import RevisionConflict
        store = self.store()
        store.save(self.params(), expected_revision=0)
        with self.assertRaises(RevisionConflict):
            store.save(self.params(tp_mult=3.5), expected_revision=0)
        self.assertEqual(store.get('btc', '1h')['tp_mult'], 2.8)

    def test_symbol_and_timeframe_are_isolated(self):
        store = self.store()
        store.save(self.params(), expected_revision=0)
        self.assertIsNone(store.get('ETH/USDT', '1h'))
        self.assertIsNone(store.get('BTC/USDT', '4h'))

    def test_non_spot_and_nonfinite_values_are_rejected(self):
        for changes in [dict(symbol='BTC/USDT:USDT'), dict(symbol='BTC/ETH'),
                        dict(sl_mult=float('nan')), dict(tp_mult=float('inf')),
                        dict(min_ai_confidence=101.), dict(timeframe='7h')]:
            with self.subTest(changes=changes), self.assertRaises(ValidationError):
                self.params(**changes)

    def test_concurrent_approval_has_only_one_winner(self):
        from storage.strategy_store import RevisionConflict
        store = self.store()

        def approve(_):
            try:
                store.save(self.params(), expected_revision=0)
                return True
            except RevisionConflict:
                return False

        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(sum(pool.map(approve, range(2))), 1)

    def test_resolver_prefers_approval_and_normalizes_fractional_fallback(self):
        from strategy.resolver import resolve_strategy
        store = self.store()
        defaults = dict(min_ai_confidence=0.62, sl_mult=1.5, tp_mult=2.)
        fallback = resolve_strategy('btc', '1h', defaults, store=store)
        self.assertEqual(fallback['min_ai_confidence'], 62.)
        self.assertEqual(fallback['revision'], 0)
        store.save(self.params(), expected_revision=0)
        approved = resolve_strategy('btc', '1h', defaults, store=store)
        self.assertEqual(approved['min_ai_confidence'], 56.)
        self.assertEqual(approved['sl_mult'], 1.7)
