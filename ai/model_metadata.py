import math
from ai.features import FEATURE_COLUMNS


def predictor_threshold(predictor):
    value = getattr(predictor, 'optimal_threshold_pct', None)
    return float(value) if value is not None else 62.


def validate_artifact(artifact, timeframe):
    columns = artifact.get('feature_columns', [])
    if not columns or len(set(columns)) != len(columns) or not set(columns) <= set(FEATURE_COLUMNS):
        raise ValueError('Model feature schema is incompatible.')
    if artifact.get('timeframe', timeframe) != timeframe:
        raise ValueError('Model timeframe differs from its requested timeframe.')
    threshold = artifact.get('optimal_threshold_pct')
    if threshold is not None and not (math.isfinite(threshold) and 0 <= threshold <= float(50 + 50)):
        raise ValueError('Invalid model confidence threshold.')
    ensemble = artifact.get('ensemble_models', {})
    if ensemble:
        weights = [float(w) for w, _ in ensemble.values()]
        if not all(math.isfinite(w) and w > 0 for w in weights) or abs(sum(weights) - 1.) > 1e-6:
            raise ValueError('Ensemble weights must be positive and sum to one.')
        models = [m for _, m in ensemble.values()]
    else:
        models = [artifact.get('model')]
    if any(not callable(getattr(m, 'predict_proba', None)) or
           list(getattr(m, 'classes_', [])) != [0, 1] for m in models):
        raise ValueError('Model must provide binary probabilities in the expected class order.')
