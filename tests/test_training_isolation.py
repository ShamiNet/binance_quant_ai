from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from ai.auto_store import dump_artifact, exclusive_lock


class TrainingIsolationTests(unittest.TestCase):
    def test_candidate_output_does_not_target_live_models(self):
        from ai.trainer import SpotAIModelTrainer
        with tempfile.TemporaryDirectory() as temporary:
            trainer = SpotAIModelTrainer(models_dir=Path(temporary) / 'candidate')
            self.assertEqual(trainer.get_model_path('1h').parent, Path(temporary) / 'candidate')

    def test_interrupted_artifact_save_keeps_previous_model(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'active.joblib'
            path.write_bytes(b'old')
            with patch('ai.auto_store.os.replace', side_effect=OSError('interrupted')):
                with self.assertRaises(OSError):
                    dump_artifact({'fixture': True}, path)
            self.assertEqual(path.read_bytes(), b'old')
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_training_lock_refuses_second_job(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'training.lock'
            with exclusive_lock(path):
                with self.assertRaises(OSError):
                    with exclusive_lock(path):
                        self.fail('Concurrent training admitted')
