"""Use the same timestamp-aligned predictor contract as scanner and backtest."""
import numpy as np
import pandas as pd
from ai.features import build_features


def indexed_candles(frame):
    result = frame.copy()
    if 'timestamp' in result:
        result.index = pd.to_datetime(result['timestamp'], unit='ms', utc=True)
    if not isinstance(result.index, pd.DatetimeIndex):
        raise ValueError('Prediction requires timestamped candles.')
    return result


async def compute_probabilities(inspector, frame, symbol, timeframe):
    predictor = inspector._get_predictor(timeframe)
    if not getattr(predictor, 'is_ready', False):
        return [0.] * len(frame)
    market = indexed_candles(frame)
    btc = market if symbol == 'BTC/USDT' else indexed_candles(
        await inspector._fetch_ohlcv_df('BTC/USDT', timeframe, limit=max(len(frame), 120)))
    features = build_features(market, btc_df=btc)
    probabilities = np.asarray(predictor.predict_batch_probabilities(features), dtype=float)
    if len(probabilities) != len(frame) or not np.isfinite(probabilities).all():
        raise ValueError('Invalid predictor output alignment.')
    return (probabilities / float(50 + 50)).tolist()
