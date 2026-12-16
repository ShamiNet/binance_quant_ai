import unittest
from unittest.mock import MagicMock, patch
import pandas as pd
import numpy as np
from ai.predictor import SpotAIPredictor


class ClosedPredictionTests(unittest.TestCase):
    def test_closed_only_uses_latest_feature_row(self):
        predictor = MagicMock()
        predictor.is_ready = True
        predictor.feature_columns = ["feature"]
        predictor.ensemble_models = {}
        predictor.legacy_model.predict_proba.return_value = np.array([[0.2, 0.8]])
        frame = pd.DataFrame({"feature": [1., 2., 3.]})
        with patch("ai.predictor.build_features", return_value=frame):
            self.assertEqual(SpotAIPredictor.predict_probability(
                predictor, frame, closed_only=True), 80.)
            self.assertEqual(predictor.legacy_model.predict_proba.call_args.args[0].iloc[0, 0], 3.)
            self.assertEqual(SpotAIPredictor.predict_probability(predictor, frame), 80.)
            self.assertEqual(predictor.legacy_model.predict_proba.call_args.args[0].iloc[0, 0], 2.)
