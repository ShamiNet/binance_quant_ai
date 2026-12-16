"""Chronological model selection and validation before writing an artifact."""
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from ai.temporal_validation import split_holdout


def require_binary(labels):
    if set(labels) != {0, 1}:
        raise ValueError("Both binary outcomes are required for model validation.")


def training_windows(frame, embargo):
    if not embargo.total_seconds() > 0 or frame.index.hasnans:
        raise ValueError("Invalid training timestamps or embargo.")
    development, test = split_holdout(frame, embargo)
    fit, threshold = split_holdout(development, embargo)
    for window in (fit, threshold, test):
        require_binary(window["target"])
    return fit, threshold, test


def checked_folds(splitter, features, labels):
    folds = list(splitter.split(features))
    for train, validation in folds:
        require_binary(labels.iloc[train])
        require_binary(labels.iloc[validation])
    return folds


def probabilities(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not values.size or not ((values >= 0) & (values <= 1)).all():
        raise ValueError("Invalid model probabilities.")
    return values


def holdout_quality(labels, scores):
    require_binary(labels)
    scores = probabilities(scores)
    auc = float(roc_auc_score(labels, scores))
    ap = float(average_precision_score(labels, scores))
    prevalence = float(np.mean(labels))
    if auc <= 0.5 or ap <= prevalence:
        raise ValueError(f"Model failed holdout baselines: AUC={auc}, AP={ap}, prevalence={prevalence}")
    return dict(roc_auc=auc, average_precision=ap, prevalence=prevalence,
                brier_score=float(brier_score_loss(labels, scores)))
