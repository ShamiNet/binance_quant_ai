import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from ai.auto_policy import judge, INTERVALS, ready_at
from ai.auto_store import Store
from ai.auto_training import tick


class TrainingPresentationTests(unittest.TestCase):
    def test_contract_retains_result_during_new_candidate(self):
        from ai.training_presentation import present
        result = {'at': 12, 'phase': 'rejected', 'accepted': False,
                  'reason_codes': ['auc_floor'], 'candidate': {'auc': .52},
                  'incumbent': {'auc': .6}}
        frame = {'phase': 'awaiting_future_data', 'next_due': 22,
                 'last_attempt': 15, 'pending': {'created': 18, 'horizon': 24},
                 'last_result': result, 'validation_ready_at': 7}
        view = present({'frames': {'1m': frame}})['frames'][0]
        self.assertEqual(view['timeframe'], '1m')
        self.assertEqual(view['validation_ready_at'], ready_at(18, '1m', 24))
        self.assertEqual(view['next_eligible_at'], 22)
        self.assertEqual(view['last_completed_at'], 12)
        self.assertEqual(view['decision'], 'rejected')
        self.assertEqual(view['reason_codes'], ['auc_floor'])
        self.assertEqual(view['candidate_metrics'], {'auc': .52})

    def test_missing_evidence_and_terminal_phases_are_honest(self):
        from ai.training_presentation import present
        for phase in ('idle', 'failed', 'superseded', 'rolled_back'):
            view = present({'frames': {'1m': {'phase': phase, 'validation_ready_at': 42}}})['frames'][0]
            self.assertIsNone(view['validation_ready_at'])
            self.assertIsNone(view['last_completed_at'])
            self.assertIsNone(view['candidate_metrics'])
            self.assertEqual(view['reason_codes'], [] if phase == 'idle' else [phase])

    def test_judge_reports_actual_failed_gates(self):
        y = np.tile([0, 1], 96)
        result = judge(y, np.full(len(y), .5), np.where(y, .8, .2),
                       np.arange(len(y)), .6, .6)
        self.assertFalse(result['accepted'])
        self.assertIn('auc_floor', result['reason_codes'])
        self.assertIn('selection_count', result['reason_codes'])
        self.assertNotIn('invalid_or_insufficient_evaluation', result['reason_codes'])

    def test_terminal_failure_keeps_previous_completed_result(self):
        with tempfile.TemporaryDirectory() as temporary:
            prior = {'at': 3, 'phase': 'rejected', 'accepted': False, 'reason': 'quality_gate_rejected'}
            state = {'frames': {tf: {'next_due': 99 ** 4, 'phase': 'idle', 'pending': None}
                                for tf in INTERVALS}, 'history': []}
            state['frames']['1m'].update(next_due=0, last_result=prior)
            Store(temporary).save(state)
            def fail(*args):
                raise RuntimeError('private detail')
            tick(temporary, fail, fail, clock=lambda: 15)
            frame = Store(temporary).read()['frames']['1m']
            self.assertEqual(frame['last_result'], prior)
            self.assertEqual(frame['current_reason_codes'], ['training_failed'])
            self.assertEqual(frame['last_attempt'], 15)
            self.assertNotIn('private detail', str(frame))
    def test_interrupted_promotion_retains_completed_evidence(self):
        from ai.auto_store import fingerprint
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            active = root / 'models/spot_lgbm_1m.joblib'
            active.parent.mkdir()
            active.write_bytes(b'promoted')
            pending = {'created': 10, 'candidate_hash': fingerprint(active), 'incumbent_hash': 'old',
                       'directory': 'models/auto_candidates/retained'}
            state = {'frames': {'1m': {'next_due': 22, 'pending': pending,
                     'promotion_decision': {'accepted': True, 'reason_codes': ['passed']}}}}
            Store(root).save(state)
            tick(root, None, None, clock=lambda: 15)
            self.assertEqual(Store(root).read()['frames']['1m']['last_result']['phase'], 'promoted')

    def test_rollback_records_current_reason_without_losing_evaluation(self):
        from ai.auto_store import fingerprint
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / 'models/auto_candidates/retained'
            directory.mkdir(parents=True)
            active = root / 'models/spot_lgbm_1m.joblib'
            active.write_bytes(b'new')
            previous = directory / 'incumbent.joblib'
            previous.write_bytes(b'old')
            result = {'at': 12, 'phase': 'promoted', 'reason_codes': ['passed']}
            pending = {'directory': str(directory.relative_to(root)),
                       'candidate_hash': fingerprint(active), 'incumbent_hash': fingerprint(previous)}
            Store(root).save({'frames': {'1m': {'rollback': pending, 'last_result': result}}})
            Store(root).rollback('1m')
            frame = Store(root).read()['frames']['1m']
            self.assertEqual(frame['last_result'], result)
            self.assertEqual(frame['current_reason_codes'], ['rolled_back'])
            self.assertGreater(frame['last_transition_at'], 0)

    def test_legacy_rejection_does_not_invent_failed_gates(self):
        from ai.training_presentation import present
        view = present({'frames': {'1m': {'last_result': {
            'phase': 'rejected', 'reason': 'quality_gate_rejected'}}}})['frames'][0]
        self.assertEqual(view['reason_codes'], ['legacy_quality_details_unavailable'])
    def test_invalid_evaluation_identifies_missing_evidence(self):
        result = judge([0, 1], [.2, .8], [.3, .7], [1, 2], .6, .6)
        self.assertEqual(result['reason_codes'], ['insufficient_samples'])
    def test_tick_migrates_legacy_history_before_other_frames_prune_it(self):
        with tempfile.TemporaryDirectory() as temporary:
            record = {'timeframe': '1m', 'at': 3, 'phase': 'rejected', 'accepted': False}
            newer = {'timeframe': '5m', 'at': 8, 'phase': 'promoted', 'accepted': True}
            state = {'frames': {tf: {'next_due': 99 ** 4, 'phase': 'idle', 'pending': None}
                                for tf in INTERVALS}, 'history': [record,
                     {'timeframe': '5m', 'at': 4, 'phase': 'rejected'}]}
            state['frames']['5m']['last_result'] = newer
            Store(temporary).save(state)
            tick(temporary, None, None, clock=lambda: 15)
            saved = Store(temporary).read()
            self.assertEqual(saved['frames']['1m'].get('last_result'), record)
            self.assertEqual(saved['frames']['5m']['last_result'], newer)
            saved['history'] = []
            Store(temporary).save(saved)
            from ai.training_presentation import present
            view = present(Store(temporary).read())['frames'][0]
            self.assertEqual(view['decision'], 'rejected')
            self.assertEqual(view['last_completed_at'], 3)
    def test_history_migration_selects_latest_valid_completion(self):
        with tempfile.TemporaryDirectory() as temporary:
            record = {'timeframe': '1m', 'at': 9, 'phase': 'promoted', 'accepted': True}
            state = {'frames': {'1m': {'next_due': 99 ** 4, 'phase': 'idle', 'pending': None,
                     'last_result': {'timeframe': '1m', 'at': 2, 'phase': 'rejected'}}},
                     'history': [record, {'timeframe': '1m', 'at': 4, 'phase': 'rejected'},
                                 {'timeframe': '1m', 'at': 12, 'phase': 'training'},
                                 {'timeframe': '1m', 'at': 'invalid', 'phase': 'rejected'}]}
            Store(temporary).save(state)
            tick(temporary, None, None, clock=lambda: 15)
            self.assertEqual(Store(temporary).read()['frames']['1m']['last_result'], record)
