import pickle
import unittest
import numpy as np
import pandas as pd
from xgboost import XGBClassifier


class PortableModelTests(unittest.TestCase):
    def test_json_backed_xgb_roundtrip_preserves_predictions(self):
        from ai.portable_xgb import PortableXGBClassifier
        data = pd.DataFrame({'a': np.arange(55), 'b': np.sin(np.arange(55))})
        labels = (data['b'] > 0).astype(int)
        fitted = XGBClassifier(n_estimators=7, max_depth=2, n_jobs=1, random_state=42).fit(data, labels)
        portable = PortableXGBClassifier.from_estimator(fitted)
        restored = pickle.loads(pickle.dumps(portable))
        np.testing.assert_allclose(fitted.predict_proba(data), restored.predict_proba(data), atol=1e-7)
        self.assertNotIn('_Booster', portable.__getstate__())
        self.assertIn('_portable_json_model', portable.__getstate__())
