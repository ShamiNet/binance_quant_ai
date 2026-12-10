from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.indicators import add_technical_indicators

FEATURE_COLUMNS: list[str] = [
    "rsi_14",
    "macd_hist_pct",
    "atr_pct",
    "volume_ratio",
    "ema_20_dist_pct",
    "ema_50_dist_pct",
    "ema_200_dist_pct",
    "ema_20_50_spread_pct",
    "adx_14",
    "bb_width_pct",
    "roc_6_pct",
    "roc_24_pct",
    "body_to_range_ratio",
    "btc_ema_50_dist_pct",
    "btc_rsi_14",
    "btc_roc_24_pct",
    "rel_strength_vs_btc_24",
]


def _compute_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["high"]
    low = df["low"]
    close = df["close"]

    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.ewm(alpha=1 / period, adjust=False).mean().replace(0, np.nan)
    plus_di = 100.0 * (pd.Series(plus_dm, index=df.index).ewm(alpha=1 / period, adjust=False).mean() / atr)
    minus_di = 100.0 * (pd.Series(minus_dm, index=df.index).ewm(alpha=1 / period, adjust=False).mean() / atr)

    dx = 100.0 * ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan))
    return dx.ewm(alpha=1 / period, adjust=False).mean().fillna(20.0)


def build_features(
    df: pd.DataFrame,
    btc_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """بناء مصفوفة الميزات الكمية للعملة مدمجة بسياق السوق العام للبيتكوين."""
    enriched = add_technical_indicators(df).copy()
    close = enriched["close"].replace(0, np.nan)

    enriched["macd_hist_pct"] = (enriched["macd_hist"] / close) * 100.0
    enriched["atr_pct"] = (enriched["atr_14"] / close) * 100.0
    enriched["ema_20_dist_pct"] = ((close - enriched["ema_20"]) / enriched["ema_20"]) * 100.0
    enriched["ema_50_dist_pct"] = ((close - enriched["ema_50"]) / enriched["ema_50"]) * 100.0
    enriched["ema_200_dist_pct"] = ((close - enriched["ema_200"]) / enriched["ema_200"]) * 100.0
    enriched["ema_20_50_spread_pct"] = ((enriched["ema_20"] - enriched["ema_50"]) / enriched["ema_50"]) * 100.0

    # قوة الاتجاه ADX وانضغاط البولينجر
    enriched["adx_14"] = _compute_adx(enriched, period=14)
    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    enriched["bb_width_pct"] = ((4.0 * bb_std) / bb_mid.replace(0, np.nan)) * 100.0

    # الزخم السعري وشكل الشمعة
    enriched["roc_6_pct"] = close.pct_change(6) * 100.0
    enriched["roc_24_pct"] = close.pct_change(24) * 100.0
    candle_range = (enriched["high"] - enriched["low"]).replace(0, np.nan)
    enriched["body_to_range_ratio"] = ((enriched["close"] - enriched["open"]).abs() / candle_range).fillna(0.5)

    # سياق البيتكوين القائد (BTC Market Regime)
    ref_btc = btc_df if (btc_df is not None and len(btc_df) >= 60) else df
    btc_enriched = add_technical_indicators(ref_btc).copy()
    btc_close = btc_enriched["close"].replace(0, np.nan)

    btc_context = pd.DataFrame(index=btc_enriched.index)
    btc_context["btc_ema_50_dist_pct"] = ((btc_close - btc_enriched["ema_50"]) / btc_enriched["ema_50"]) * 100.0
    btc_context["btc_rsi_14"] = btc_enriched["rsi_14"]
    btc_context["btc_roc_24_pct"] = btc_close.pct_change(24) * 100.0

    enriched = enriched.join(btc_context, how="left")
    enriched[["btc_ema_50_dist_pct", "btc_rsi_14", "btc_roc_24_pct"]] = (
        enriched[["btc_ema_50_dist_pct", "btc_rsi_14", "btc_roc_24_pct"]].ffill().fillna(0.0)
    )
    enriched["rel_strength_vs_btc_24"] = enriched["roc_24_pct"] - enriched["btc_roc_24_pct"]

    return enriched


def create_triple_barrier_labels(
    df: pd.DataFrame,
    horizon: int = 24,
    tp_atr_mult: float = 2.0,
    sl_atr_mult: float = 1.5,
) -> pd.DataFrame:
    """تصنيف الفرص بأسلوب الحواجز الثلاثة (Triple-Barrier Labeling)."""
    data = df.copy()
    closes = data["close"].to_numpy()
    highs = data["high"].to_numpy()
    lows = data["low"].to_numpy()
    atrs = data["atr_14"].to_numpy()

    n = len(data)
    targets = np.full(n, np.nan)

    for i in range(n - horizon):
        entry = closes[i]
        atr = atrs[i]
        if np.isnan(atr) or atr <= 0:
            continue

        tp_level = entry + (tp_atr_mult * atr)
        sl_level = entry - (sl_atr_mult * atr)

        label = 0
        for j in range(i + 1, i + horizon + 1):
            if lows[j] <= sl_level:
                label = 0
                break
            if highs[j] >= tp_level:
                label = 1
                break
        targets[i] = label

    data["target"] = targets
    return data.dropna(subset=FEATURE_COLUMNS + ["target"]).copy()