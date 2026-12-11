"""Conservative schedules and a single prospective promotion decision."""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

HOUR = 60 * 60
DAY = 24 * HOUR
INTERVALS = {'1m': 6 * HOUR, '5m': 12 * HOUR, '15m': DAY,
             '1h': 3 * DAY, '4h': 7 * DAY, '1d': 30 * DAY}
BAR_SECONDS = {'1m': 60, '5m': 5 * 60, '15m': 15 * 60,
               '1h': HOUR, '4h': 4 * HOUR, '1d': DAY}


def horizon(timeframe):
    return 16 if timeframe in {'4h', '1d'} else 24

def evaluation_bars(timeframe, label_horizon=None):
    return 4 * (label_horizon or horizon(timeframe))


def ready_at(created, timeframe, label_horizon=None):
    span = label_horizon or horizon(timeframe)
    return created + (evaluation_bars(timeframe, span) + span) * BAR_SECONDS[timeframe]

def judge(y, candidate, incumbent, groups, candidate_threshold, incumbent_threshold, block_bars=24):
    result = {'accepted': False, 'reason': 'invalid_or_insufficient_evaluation',
              'reason_codes': ['invalid_or_insufficient_evaluation']}
    y, candidate, incumbent, groups = map(np.asarray, (y, candidate, incumbent, groups))
    if any(a.ndim != 1 for a in (y, candidate, incumbent, groups)):
        result['reason_codes'] = ['invalid_dimensions']
        return result
    if not (len(y) == len(candidate) == len(incumbent) == len(groups)):
        result['reason_codes'] = ['unaligned_samples']
        return result
    if len(y) < 120:
        result['reason_codes'] = ['insufficient_samples']
        return result
    if not np.isin(y, [0, 1]).all() or min(np.sum(y == 0), np.sum(y == 1)) < 20:
        result['reason_codes'] = ['invalid_or_insufficient_labels']
        return result
    for probabilities in (candidate, incumbent):
        if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
            result['reason_codes'] = ['invalid_probabilities']
            return result
    if not all(np.isfinite(t) and 0 < t < 1 for t in (candidate_threshold, incumbent_threshold)):
        result['reason_codes'] = ['invalid_thresholds']
        return result
    timestamps = np.unique(groups)
    if len(timestamps) < 4 * block_bars:
        result['reason_codes'] = ['insufficient_timestamps']
        return result

    def metrics(p, threshold):
        selected = p >= threshold
        return {'auc': float(roc_auc_score(y, p)),
                'ap': float(average_precision_score(y, p)),
                'brier': float(np.mean((p - y) ** 2)),
                'selected': int(selected.sum()),
                'precision': float(y[selected].mean()) if selected.any() else 0.}

    new = metrics(candidate, candidate_threshold)
    old = metrics(incumbent, incumbent_threshold)
    # Keep correlated symbols together and use moving blocks of timestamps.
    losses = (candidate - y) ** 2 - (incumbent - y) ** 2
    sums = np.array([losses[groups == t].sum() for t in timestamps])
    counts = np.array([np.sum(groups == t) for t in timestamps])
    rng = np.random.default_rng(42)
    estimates = []
    block = max(block_bars, int(np.sqrt(len(timestamps))))
    for _ in range(255):
        starts = rng.integers(0, len(timestamps), size=len(timestamps) // block + 1)
        indices = np.concatenate([(s + np.arange(block)) % len(timestamps) for s in starts])[:len(timestamps)]
        estimates.append(float(sums[indices].sum() / counts[indices].sum()))
    upper = float(np.quantile(estimates, .95))
    gates = {
        'auc_floor': new['auc'] >= .55,
        'auc_improvement': new['auc'] >= old['auc'] + .01,
        'average_precision': new['ap'] >= max(float(y.mean()) * 1.05, old['ap']),
        'brier_improvement': new['brier'] < min(old['brier'], float(y.mean() * (1 - y.mean()))),
        'selection_count': new['selected'] >= 20,
        'selected_precision': new['precision'] >= max(.55, old['precision']),
        'brier_confidence': upper < 0,
    }
    reasons = [code for code, passed in gates.items() if not passed]
    accepted = not reasons
    return {'accepted': accepted, 'reason': 'passed' if accepted else 'quality_gate_rejected',
            'reason_codes': reasons or ['passed'],
            'candidate': new, 'incumbent': old, 'samples': len(y),
            'timestamps': len(timestamps), 'brier_delta_upper': upper}
