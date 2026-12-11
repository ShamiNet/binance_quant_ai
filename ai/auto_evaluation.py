"""Evaluate frozen models once, on a fixed post-training future window."""
import numpy as np
import pandas as pd
import joblib
from ai.features import build_features, create_triple_barrier_labels
from ai.temporal_validation import validate_training_history
from ai.model_metadata import validate_artifact
from ai.auto_policy import BAR_SECONDS, evaluation_bars, horizon, judge
from ai.auto_store import fingerprint
from backtest.history import closed_history

def prospective_rows(datasets, timeframe, created, label_horizon=None):
    start = pd.Timestamp(created, unit='s', tz='UTC')
    span = label_horizon or horizon(timeframe)
    end = start + pd.Timedelta(seconds=evaluation_bars(timeframe, span) * BAR_SECONDS[timeframe])
    frames = {symbol: closed_history(frame, timeframe) for symbol, frame in datasets.items()}
    for frame in frames.values():
        validate_training_history(frame, timeframe)
    if 'BTC/USDT' not in frames or len(frames) < 3:
        raise ValueError('Insufficient independent symbol history')
    results = []
    for symbol, frame in frames.items():
        enriched = build_features(frame, btc_df=frames['BTC/USDT'])
        labeled = create_triple_barrier_labels(enriched, horizon=span)
        selected = labeled.loc[(labeled.index >= start) & (labeled.index < end)].copy()
        selected = selected.loc[(selected['close'] > selected['ema_50']) &
                                (selected['ema_20'] > selected['ema_50']) &
                                (selected['macd_hist'] > 0)]
        selected['symbol'] = symbol
        results.append(selected)
    return pd.concat(results).sort_index()


def probabilities(artifact, frame):
    features = frame[artifact['feature_columns']]
    if artifact.get('ensemble_models'):
        return sum(weight * model.predict_proba(features)[:, 1]
                   for weight, model in artifact['ensemble_models'].values())
    return artifact['model'].predict_proba(features)[:, 1]


def evaluate(root, timeframe, pending, datasets):
    directory = (root / pending['directory']).resolve()
    if not directory.is_relative_to((root / 'models/auto_candidates').resolve()):
        raise ValueError('Invalid candidate path')
    candidate_path = directory / 'candidate.joblib'
    incumbent_path = directory / 'incumbent.joblib'
    if fingerprint(candidate_path) != pending['candidate_hash']:
        raise ValueError('Candidate changed')
    if fingerprint(incumbent_path) != pending['incumbent_hash']:
        raise ValueError('Incumbent snapshot changed')
    candidate = joblib.load(candidate_path)
    validate_artifact(candidate, timeframe)
    span = pending['horizon']
    if candidate.get('horizon') != span:
        raise ValueError('Candidate target horizon changed')
    rows = prospective_rows(datasets, timeframe, pending['created'], span)
    if rows.empty:
        return {'accepted': False, 'reason': 'insufficient_future_candidates'}
    new = probabilities(candidate, rows)
    old_threshold = .6
    old = np.full(len(rows), .5)
    if pending['incumbent_hash']:
        incumbent = joblib.load(incumbent_path)
        validate_artifact(incumbent, timeframe)
        if incumbent.get('horizon') != span:
            raise ValueError('Incumbent target horizon differs')
        old = probabilities(incumbent, rows)
        old_threshold = incumbent.get('optimal_threshold_pct', 60.) / (50 + 50)
    return judge(rows['target'].to_numpy(), new, old, rows.index.asi8,
                 candidate.get('optimal_threshold_pct', 60.) / (50 + 50), old_threshold, block_bars=span)
