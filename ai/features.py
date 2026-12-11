from __future__ import annotations

import numpy as np
import pandas as pd

from ai.advanced_indicators import add_microstructure_features, compute_adx_series
from analysis.indicators import add_technical_indicators

FEATURE_COLUMNS: list[str] = [
    "rsi_14",
    "rsi_slope_3",
    "macd_hist_pct",
    "atr_pct",
    "volatility_regime_ratio",
    "volume_ratio",
    "obv_slope_10",
    "vol_price_corr_14",
    "ema_20_dist_pct",
    "ema_50_dist_pct",
    "ema_200_dist_pct",
    "ema_20_50_spread_pct",
    "adx_14",
    "bb_width_pct",
    "roc_6_pct",
    "roc_24_pct",
    "body_to_range_ratio",
    "upper_wick_ratio",
    "lower_wick_ratio",
    "btc_ema_50_dist_pct",
    "btc_rsi_14",
    "btc_roc_24_pct",
    "rel_strength_vs_btc_24",
]


def build_features(
    df: pd.DataFrame,
    btc_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """بناء مصفوفة الميزات الكمية المتقدمة للعملة مدمجة بسياق البيتكوين وتدفق السيولة."""
    enriched = add_technical_indicators(df).copy()
    close = enriched["close"].replace(0, np.nan)

    enriched["macd_hist_pct"] = (enriched["macd_hist"] / close) * 100.0
    enriched["atr_pct"] = (enriched["atr_14"] / close) * 100.0
    enriched["ema_20_dist_pct"] = ((close - enriched["ema_20"]) / enriched["ema_20"]) * 100.0
    enriched["ema_50_dist_pct"] = ((close - enriched["ema_50"]) / enriched["ema_50"]) * 100.0
    enriched["ema_200_dist_pct"] = ((close - enriched["ema_200"]) / enriched["ema_200"]) * 100.0
    enriched["ema_20_50_spread_pct"] = ((enriched["ema_20"] - enriched["ema_50"]) / enriched["ema_50"]) * 100.0

    enriched["adx_14"] = compute_adx_series(enriched, period=14)
    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    enriched["bb_width_pct"] = ((4.0 * bb_std) / bb_mid.replace(0, np.nan)) * 100.0

    enriched["roc_6_pct"] = close.pct_change(6) * 100.0
    enriched["roc_24_pct"] = close.pct_change(24) * 100.0
    candle_range = (enriched["high"] - enriched["low"]).replace(0, np.nan)
    enriched["body_to_range_ratio"] = ((enriched["close"] - enriched["open"]).abs() / candle_range).fillna(0.5)

    enriched = add_microstructure_features(enriched)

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
    tp_atr_mult: float = 2.1,
    sl_atr_mult: float = 1.4,
    roundtrip_fee_pct: float = 0.002,
) -> pd.DataFrame:
    """تصنيف الفرص بأسلوب الحواجز الثلاثة مع احتساب عمولات التداول لتقليل الضوضاء."""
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

        tp_level = entry * (1.0 + roundtrip_fee_pct) + (tp_atr_mult * atr)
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

