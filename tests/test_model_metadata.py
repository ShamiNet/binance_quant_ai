import unittest
from types import SimpleNamespace


class ModelMetadataTests(unittest.TestCase):
    def test_threshold_uses_the_actual_loaded_artifact_field(self):
        from ai.model_metadata import predictor_threshold
        self.assertEqual(predictor_threshold(SimpleNamespace(optimal_threshold_pct=38.88)), 38.88)
        self.assertEqual(predictor_threshold(SimpleNamespace()), 62.)

    def test_invalid_artifact_schema_weights_and_threshold_are_rejected(self):
        from ai.model_metadata import validate_artifact
        from ai.features import FEATURE_COLUMNS
        model = SimpleNamespace(classes_=[0, 1], predict_proba=lambda rows: rows)
        base = dict(feature_columns=FEATURE_COLUMNS, timeframe='1h',
                    optimal_threshold_pct=42., ensemble_models={'one': (1., model)})
        validate_artifact(base, '1h')
        for change in [dict(feature_columns=['unknown']), dict(optimal_threshold_pct=float('nan')),
                       dict(timeframe='4h'), dict(ensemble_models={'one': (0.5, model)})]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_artifact(base | change, '1h')
