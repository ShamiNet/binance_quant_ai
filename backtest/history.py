"""Reject unsupported timeframes and exclude candles that have not closed."""
import pandas as pd

TIMEFRAMES = ('1s', '5s', '15s', '30s', '1m', '5m', '15m', '1h', '4h', '1d')


def closed_history(frame, timeframe):
    if timeframe not in TIMEFRAMES:
        raise ValueError('Unsupported timeframe.')
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError('History requires a datetime index.')
    duration = pd.Timedelta(timeframe.replace('m', 'min'))
    now = pd.Timestamp.now(tz='UTC')
    index = pd.to_datetime(frame.index, utc=True)
    return frame.loc[index + duration <= now].copy()
