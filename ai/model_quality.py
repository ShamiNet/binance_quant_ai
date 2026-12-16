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


def holdout_quality(labels, scores, threshold=.5):
    require_binary(labels)
    scores = probabilities(scores)
    labels = np.asarray(labels)
    if labels.ndim != 1 or len(labels) != len(scores) or not np.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError('Unaligned holdout or invalid classification threshold')
    auc = float(roc_auc_score(labels, scores))
    ap = float(average_precision_score(labels, scores))
    prevalence = float(np.mean(labels))
    if auc <= 0.5 or ap <= prevalence:
        raise ValueError(f"Model failed holdout baselines: AUC={auc}, AP={ap}, prevalence={prevalence}")
    selected = scores >= threshold
    tp = int(np.sum(selected & (labels == 1)))
    fp = int(np.sum(selected & (labels == 0)))
    fn = int(np.sum(~selected & (labels == 1)))
    bins = []
    bucket = np.minimum((scores * 10).astype(int), 9)
    for index in range(10):
        mask = bucket == index
        if mask.any():
            bins.append(dict(lower=index/10, upper=(index+1)/10, samples=int(mask.sum()),
                             mean_probability=float(scores[mask].mean()), observed_rate=float(labels[mask].mean())))
    ece = sum(b['samples']/len(labels)*abs(b['mean_probability']-b['observed_rate']) for b in bins)
    brier = float(brier_score_loss(labels, scores))
    baseline = prevalence * (1-prevalence)
    return dict(roc_auc=auc, average_precision=ap, prevalence=prevalence,
                brier_score=brier, brier_baseline=baseline, brier_skill=1-brier/baseline,
                samples=len(labels), positives=int((labels == 1).sum()), negatives=int((labels == 0).sum()),
                classification_threshold=float(threshold), selected=int(selected.sum()),
                precision=tp/(tp+fp) if tp+fp else None, recall=tp/(tp+fn),
                f1=2*tp/(2*tp+fp+fn), calibration_bins=bins, calibration_ece=ece,
                evidence_status='limited_sample' if len(labels)<120 or min(int((labels==1).sum()),int((labels==0).sum()))<20 else 'holdout_measured',
                warning='Classifier holdout metrics do not establish trading profitability or absence of drift.')
