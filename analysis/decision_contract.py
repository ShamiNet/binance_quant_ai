"""Shared validation for multi-timeframe decision gates."""
import math
from collections.abc import Mapping


def valid_mtf(consensus):
    if not isinstance(consensus, Mapping) or consensus.get("complete") is not True:
        return False
    score = consensus.get("mtf_consensus_pct")
    return (isinstance(score, (int, float)) and not isinstance(score, bool)
            and 0 <= score <= 100 and math.isfinite(score))


def passes_mtf(consensus, minimum):
    return valid_mtf(consensus) and consensus["mtf_consensus_pct"] >= minimum


def fresh_closed_frame(frame, timeframe, now=None):
    """Return contiguous, current closed candles or reject the snapshot."""
    import pandas as pd
    from backtest.history import TIMEFRAMES
    if timeframe not in TIMEFRAMES or not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError("Unsupported timeframe or candle index")
    duration = pd.Timedelta(timeframe.replace("m", "min"))
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    data = frame.copy()
    data.index = pd.to_datetime(data.index, utc=True)
    if data.index.hasnans or data.index.has_duplicates:
        raise ValueError("Invalid candle timestamps")
    data = data.sort_index()
    data = data.loc[data.index + duration <= now]
    if len(data) < 30 or data.index[-1] != now.floor(duration) - duration:
        raise ValueError("Missing or stale closed candles")
    if not (data.index.to_series().diff().iloc[1:] == duration).all():
        raise ValueError("Non-contiguous candles")
    return data
