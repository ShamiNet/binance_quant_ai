from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import pandas as pd
from ai.auto_training import tick
from ai.auto_store import Store
from ai.auto_policy import INTERVALS


class AutoTrainingTests(unittest.TestCase):
    def test_first_tick_trains_only_one_candidate_and_never_promotes_it(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            calls = []
            def train(data, timeframe, directory, span):
                calls.append(timeframe)
                (directory / f'spot_lgbm_{timeframe}.joblib').write_bytes(b'candidate')
            with patch('ai.auto_training.validate_file', return_value={'horizon': 24}):
                tick(root, lambda tf, pending: {}, train, clock=lambda: 10)
            state = Store(root).read()
            self.assertEqual(calls, ['1m'])
            self.assertEqual(state['frames']['1m']['phase'], 'awaiting_future_data')
            self.assertFalse((root / 'models/spot_lgbm_1m.joblib').exists())
            self.assertEqual(state['frames']['1m']['next_due'], 10 + INTERVALS['1m'])

    def test_failed_training_is_persisted_without_changing_live_model(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            active = root / 'models/spot_lgbm_1m.joblib'
            active.parent.mkdir()
            active.write_bytes(b'live')
            def fail(*args):
                raise RuntimeError('sensitive exception detail')
            tick(root, lambda tf, pending: {}, fail, clock=lambda: 10)
            state = Store(root).read()
            self.assertEqual(state['frames']['1m']['phase'], 'failed')
            self.assertNotIn('sensitive exception detail', str(state))
            self.assertEqual(active.read_bytes(), b'live')

    def test_unready_candidate_does_not_fetch_or_train_again(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            state = {'frames': {tf: {'next_due': 999999, 'phase': 'idle', 'pending': None}
                                for tf in INTERVALS}, 'history': []}
            state['frames']['1h']['pending'] = {'created': 10}
            Store(root).save(state)
            def forbidden(*args):
                self.fail('Candidate is not mature yet')
            tick(root, forbidden, forbidden, clock=lambda: 15)

    def test_changed_incumbent_cancels_pending_without_evaluation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            state = {'frames': {tf: {'next_due': 999999, 'phase': 'idle', 'pending': None}
                                for tf in INTERVALS}, 'history': []}
            state['frames']['1m']['pending'] = {'created': 10, 'incumbent_hash': 'old'}
            Store(root).save(state)
            def forbidden(*args):
                self.fail('Superseded candidate should be cancelled')
            tick(root, forbidden, forbidden, clock=lambda: 9999)
            self.assertEqual(Store(root).read()['frames']['1m']['phase'], 'superseded')

    def test_transient_evaluation_failure_preserves_frozen_candidate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pending = {'created': 10, 'incumbent_hash': None}
            state = {'frames': {tf: {'next_due': 999999, 'phase': 'idle', 'pending': None}
                                for tf in INTERVALS}, 'history': []}
            state['frames']['1m']['pending'] = pending
            Store(root).save(state)
            def unavailable(*args):
                raise ConnectionError('temporary')
            tick(root, unavailable, unavailable, clock=lambda: 9999)
            result = Store(root).read()['frames']['1m']
            self.assertEqual(result['pending'], pending)
            self.assertEqual(result['phase'], 'evaluation_retry')

    def test_interrupted_promotion_is_reconciled_from_journal(self):
        with tempfile.TemporaryDirectory() as temporary:
            from ai.auto_store import fingerprint
            root = Path(temporary)
            active = root / 'models/spot_lgbm_1m.joblib'
            active.parent.mkdir()
            active.write_bytes(b'promoted')
            pending = {'created': 10, 'candidate_hash': fingerprint(active), 'incumbent_hash': 'old',
                       'directory': 'models/auto_candidates/retained'}
            state = {'frames': {tf: {'next_due': 999999, 'phase': 'idle', 'pending': None}
                                for tf in INTERVALS}, 'history': []}
            state['frames']['1m'].update(pending=pending, promotion_decision={'accepted': True})
            Store(root).save(state)
            tick(root, None, None, clock=lambda: 15)
            result = Store(root).read()['frames']['1m']
            self.assertEqual(result['phase'], 'promoted')
            self.assertEqual(result['rollback'], pending)
