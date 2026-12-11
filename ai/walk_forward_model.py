"""Fresh fold-local model: no persisted ensemble participates in OOS scoring."""
import numpy as np
import lightgbm as lgb
from ai.features import FEATURE_COLUMNS, create_triple_barrier_labels
from backtest.metrics import PERCENT


class FoldPredictor:
    feature_columns = FEATURE_COLUMNS
    is_ready = True
    optimal_threshold_pct = 42.

    def __init__(self, model):
        self.model = model

    def predict_batch_probabilities(self, frame):
        features = frame[self.feature_columns]
        valid = np.isfinite(features.to_numpy(dtype=float)).all(axis=1)
        probabilities = np.zeros(len(frame))
        if valid.any():
            probabilities[valid] = self.model.predict_proba(features.loc[valid])[:, 1] * PERCENT
        return probabilities


def fit_fold_model(history, horizon):
    labeled = create_triple_barrier_labels(history, horizon=horizon)
    finite = np.isfinite(labeled[FEATURE_COLUMNS].to_numpy(dtype=float)).all(axis=1)
    labeled = labeled.loc[finite]
    if len(labeled) < 55 or labeled['target'].nunique() != 2:
        raise ValueError('Fold fitting needs enough finite samples and both target classes.')
    model = lgb.LGBMClassifier(n_estimators=55, max_depth=4, num_leaves=15,
                               learning_rate=0.05, min_child_samples=15,
                               random_state=42, n_jobs=1, verbosity=-1)
    model.fit(labeled[FEATURE_COLUMNS], labeled['target'].astype(int))
    return FoldPredictor(model), dict(fit_rows=len(labeled),
                                     fit_start=labeled.index[0].isoformat(),
                                     fit_end=labeled.index[-1].isoformat(),
                                     label_data_end=history.index[-1].isoformat())
