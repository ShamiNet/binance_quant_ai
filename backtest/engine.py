from __future__ import annotations

import math
from typing import Any
import numpy as np
import pandas as pd

from ai.features import build_features
from analysis.indicators import add_technical_indicators
from backtest.records import BacktestReport, TradeRecord
from backtest.metrics import PERCENT, BPS, equity_metrics, profit_factor
from backtest.simulation import simulate
from execution.costs import FEE, SLIPPAGE


class SpotBacktestEngine:
    """محرك اختبار رجعي واقعي للسوق الفوري (Spot Only) مدعوم بالذكاء الاصطناعي وعمولات المنصة."""

    def __init__(self, initial_capital: float = 1050., trade_amount_usdt: float = 250.,
                 fee_rate: float = FEE, slippage_bps: float = SLIPPAGE * BPS) -> None:
        values = (initial_capital, trade_amount_usdt, fee_rate, slippage_bps)
        if not all(math.isfinite(v) for v in values):
            raise ValueError('Backtest values must be finite.')
        if not 0 < trade_amount_usdt <= initial_capital or not 0 <= fee_rate < 1:
            raise ValueError('Invalid capital, trade amount or fee.')
        if not 0 <= slippage_bps <= 50:
            raise ValueError('Slippage must be between zero and fifty basis points.')
        self.initial_capital, self.trade_amount_usdt = initial_capital, trade_amount_usdt
        self.fee_rate, self.slippage_bps = fee_rate, slippage_bps

    def run(self, symbol: str, timeframe: str, df: pd.DataFrame,
            btc_df: pd.DataFrame | None = None, sl_mult: float = 1.4,
            tp_mult: float = 2.2, predictor: Any | None = None,
            min_ai_confidence: float | None = None,
            prepared_features: pd.DataFrame | None = None) -> BacktestReport:
        if not all(math.isfinite(v) and v > 0 for v in (sl_mult, tp_mult)):
            raise ValueError('ATR multipliers must be finite and positive.')
        if min_ai_confidence is not None and not (
                math.isfinite(min_ai_confidence) and 0 <= min_ai_confidence <= PERCENT):
            raise ValueError('Invalid confidence percentage.')
        if predictor is not None and not getattr(predictor, 'is_ready', False):
            raise ValueError('Requested AI model is unavailable; technical-only fallback is disabled.')
        if prepared_features is not None:
            if not prepared_features.index.equals(df.index):
                raise ValueError('Prepared features must match candle timestamps.')
            enriched = prepared_features
        else:
            enriched = build_features(df, btc_df=btc_df) if predictor is not None else add_technical_indicators(df)
        if len(enriched) <= int(2e2) or not isinstance(enriched.index, pd.DatetimeIndex):
            raise ValueError('Insufficient timestamped history.')
        if not enriched.index.is_unique or not enriched.index.is_monotonic_increasing:
            raise ValueError('Candles must have unique increasing timestamps.')
        prices = enriched[['open', 'high', 'low', 'close']].to_numpy(dtype=float)
        if not np.isfinite(prices).all() or (prices <= 0).any():
            raise ValueError('OHLC prices must be finite and positive.')
        if ((enriched['low'] > enriched[['open', 'close']].min(axis=1)).any()
                or (enriched['high'] < enriched[['open', 'close']].max(axis=1)).any()):
            raise ValueError('Invalid OHLC candle bounds.')
        threshold = min_ai_confidence
        if threshold is None:
            threshold = getattr(predictor, 'optimal_threshold_pct', None) or 42.
        probabilities = predictor.predict_batch_probabilities(enriched) if predictor is not None else None
        if probabilities is not None and (len(probabilities) != len(enriched)
                                         or not np.isfinite(probabilities).all()):
            raise ValueError('Invalid AI probability alignment.')
        enriched = enriched.copy()
        enriched.attrs['symbol'] = symbol
        capital, trades, curve = simulate(enriched, self.initial_capital, self.trade_amount_usdt,
                                         self.fee_rate, self.slippage_bps, sl_mult, tp_mult,
                                         probabilities, threshold)
        drawdown, sharpe = equity_metrics(curve, timeframe)
        wins = sum(t.pnl_usdt > 0 for t in trades)
        profit = capital - self.initial_capital
        return BacktestReport(symbol, timeframe, len(enriched), self.initial_capital,
                              round(capital, 2), round(profit, 2),
                              round(profit / self.initial_capital * PERCENT, 2),
                              len(trades), wins, len(trades) - wins,
                              round(wins / len(trades) * PERCENT, 2) if trades else 0.,
                              drawdown, sharpe, profit_factor(trades), curve, trades)
