import json
from pathlib import Path
import tempfile
import unittest
from ai.auto_store import Store, fingerprint


class AutoLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.store = Store(self.root)
        self.active = self.root / 'models/spot_lgbm_1h.joblib'
        self.active.parent.mkdir(exist_ok=True)
        self.active.write_bytes(b'incumbent')
        self.run = self.root / 'models/auto_candidates/run'
        self.run.mkdir(parents=True)
        (self.run / 'candidate.joblib').write_bytes(b'challenger')
        (self.run / 'incumbent.joblib').write_bytes(b'incumbent')
        self.pending = dict(directory=str(self.run.relative_to(self.root)), created=10,
                            candidate_hash=fingerprint(self.run / 'candidate.joblib'),
                            incumbent_hash=fingerprint(self.active))

    def test_rejection_never_writes_active_model(self):
        self.assertFalse(self.store.finish('1h', self.pending, {'accepted': False}))
        self.assertEqual(self.active.read_bytes(), b'incumbent')

    def test_promotion_is_atomic_and_keeps_rollback_copy(self):
        self.assertTrue(self.store.finish('1h', self.pending, {'accepted': True}))
        self.assertEqual(self.active.read_bytes(), b'challenger')
        self.assertEqual((self.run / 'incumbent.joblib').read_bytes(), b'incumbent')

    def test_manual_replacement_and_tampered_candidate_are_never_overwritten(self):
        self.active.write_bytes(b'manual-model')
        with self.assertRaisesRegex(ValueError, 'changed'):
            self.store.finish('1h', self.pending, {'accepted': True})
        self.active.write_bytes(b'incumbent')
        (self.run / 'candidate.joblib').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'changed'):
            self.store.finish('1h', self.pending, {'accepted': True})

    def test_state_roundtrip_and_corruption_fail_closed(self):
        state = {'frames': {'1h': {'pending': self.pending}}}
        self.store.save(state)
        self.assertEqual(self.store.read(), state)
        self.store.path.write_text('{bad', encoding='utf-8')
        with self.assertRaises(ValueError):
            self.store.read()

    def test_rollback_restores_frozen_incumbent_only_if_current_is_promoted_model(self):
        self.store.finish('1h', self.pending, {'accepted': True})
        self.store.save({'frames': {'1h': {'rollback': self.pending}}})
        self.store.rollback('1h')
        self.assertEqual(self.active.read_bytes(), b'incumbent')
        self.active.write_bytes(b'manual-model')
        with self.assertRaises(ValueError):
            self.store.rollback('1h')
