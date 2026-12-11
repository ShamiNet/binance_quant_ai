from __future__ import annotations

import numpy as np
import pandas as pd


def compute_adx_series(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.ewm(alpha=1 / period, adjust=False).mean().replace(0, np.nan)
    plus_di = 100.0 * (pd.Series(plus_dm, index=df.index).ewm(alpha=1 / period, adjust=False).mean() / atr)
    minus_di = 100.0 * (pd.Series(minus_dm, index=df.index).ewm(alpha=1 / period, adjust=False).mean() / atr)

    dx = 100.0 * ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan))
    return dx.ewm(alpha=1 / period, adjust=False).mean().fillna(20.0)


def add_microstructure_features(df: pd.DataFrame) -> pd.DataFrame:
    """إضافة ميزات تدفق السيولة، تباين التقلب، والرفض السعري لرفع دقة التنبؤ."""
    out = df.copy()
    close = out["close"].replace(0, np.nan)
    high = out["high"]
    low = out["low"]
    open_p = out["open"]
    volume = out["volume"].fillna(0.0)

    # 1. ميل تدفق السيولة التراكمي (OBV Slope)
    price_dir = np.sign(close.diff().fillna(0.0))
    obv = (price_dir * volume).cumsum()
    obv_ema = obv.ewm(span=10, adjust=False).mean()
    vol_norm = (volume.rolling(20).mean() * 10.0).replace(0, np.nan)
    out["obv_slope_10"] = ((obv - obv_ema) / vol_norm).clip(-5.0, 5.0).fillna(0.0)

    # 2. الارتباط بين تغير السعر والسيولة (Volume-Price Correlation)
    ret_1 = close.pct_change().fillna(0.0)
    vol_chg = volume.pct_change().replace([np.inf, -np.inf], 0.0).fillna(0.0)
    out["vol_price_corr_14"] = ret_1.rolling(14).corr(vol_chg).fillna(0.0).clip(-1.0, 1.0)

    # 3. نسبة نظام التقلب (Volatility Regime Ratio)
    atr_14 = out["atr_14"]
    atr_50 = atr_14.rolling(50, min_periods=15).mean().replace(0, np.nan)
    out["volatility_regime_ratio"] = (atr_14 / atr_50).fillna(1.0).clip(0.3, 3.0)

    # 4. نسب الفتائل السعرية (Wick Rejection Ratios)
    candle_range = (high - low).replace(0, np.nan)
    upper_body = np.maximum(open_p, close)
    lower_body = np.minimum(open_p, close)
    out["upper_wick_ratio"] = ((high - upper_body) / candle_range).fillna(0.0).clip(0.0, 1.0)
    out["lower_wick_ratio"] = ((lower_body - low) / candle_range).fillna(0.0).clip(0.0, 1.0)

    # 5. تسارع الزخم (RSI Slope)
    out["rsi_slope_3"] = (out["rsi_14"] - out["rsi_14"].shift(3)).fillna(0.0)
    return out