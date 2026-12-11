"""Purge by market timestamps, never by pooled multi-symbol row counts."""
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit


def validate_training_history(frame, timeframe):
    if not isinstance(frame.index, pd.DatetimeIndex) or not frame.index.is_unique:
        raise ValueError('Training history requires unique datetime indices.')
    interval = pd.Timedelta(timeframe.replace('m', 'min'))
    if not frame.index.is_monotonic_increasing or not frame.index.to_series().diff().iloc[1:].eq(interval).all():
        raise ValueError('Training candles must be continuous at the requested timeframe.')
    values = frame[['open', 'high', 'low', 'close', 'volume']].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values[:, :4] <= 0).any() or (values[:, 4] < 0).any():
        raise ValueError('Training OHLCV values must be finite and valid.')


def split_holdout(frame, embargo):
    times = frame.index.unique().sort_values()
    if len(times) < 55:
        raise ValueError('Insufficient unique training timestamps.')
    start = times[int(len(times) * 0.8)]
    train = frame.loc[frame.index < start - embargo]
    test = frame.loc[frame.index >= start]
    if train.empty or test.empty:
        raise ValueError('Not enough data after temporal purge.')
    return train, test


class PurgedTimestampSplit:
    def __init__(self, n_splits, embargo):
        self.n_splits, self.embargo = n_splits, embargo

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits

    def split(self, X, y=None, groups=None):
        if not isinstance(X.index, pd.DatetimeIndex):
            raise ValueError('Temporal validation requires datetime indices.')
        times = X.index.unique().sort_values()
        for _, validation in TimeSeriesSplit(n_splits=self.n_splits).split(times):
            validation_times = times[validation]
            fit = np.flatnonzero(X.index < validation_times[0] - self.embargo)
            holdout = np.flatnonzero(X.index.isin(validation_times))
            if not len(fit) or not len(holdout):
                raise ValueError('Not enough history after timestamp embargo.')
            yield fit, holdout
