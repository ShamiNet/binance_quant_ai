"""Causal volume indicators; all anchors use UTC candle opening timestamps."""
import numpy as np
import pandas as pd


def money_flow_index(frame, period=14):
    typical = frame[['high', 'low', 'close']].mean(axis=1)
    flow = typical * frame.volume
    delta = typical.diff()
    positive = flow.where(delta > 0, 0.).rolling(period, min_periods=period).sum()
    negative = flow.where(delta < 0, 0.).rolling(period, min_periods=period).sum()
    total_volume = frame.volume.rolling(period, min_periods=period).sum()
    result = (50 + 50) * positive / (positive + negative)
    result = result.mask((positive + negative == 0) & (total_volume > 0), 50.)
    result = result.mask(total_volume <= 0)
    result.iloc[:period] = np.nan
    return result


def anchored_vwap(frame, anchor):
    index = pd.to_datetime(frame.index, utc=True)
    if anchor == 'week':
        keys = index.normalize() - pd.to_timedelta(index.dayofweek, unit='d')
    elif anchor == 'month':
        keys = index.strftime('%Y-%m')
    else:
        raise ValueError('Anchor must be week or month.')
    typical = frame[['high', 'low', 'close']].mean(axis=1)
    numerator = (typical * frame.volume).groupby(keys).cumsum()
    denominator = frame.volume.groupby(keys).cumsum()
    return numerator / denominator.replace(0., np.nan)
