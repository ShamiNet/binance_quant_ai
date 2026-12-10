from __future__ import annotations

import numpy as np
import pandas as pd


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """إضافة المؤشرات الفنية الأساسية إلى جدول الشموع اليابانية."""
    required_cols = {"open", "high", "low", "close", "volume"}
    if not required_cols.issubset(df.columns):
        missing = required_cols - set(df.columns)
        raise ValueError(f"الأعمدة التالية مفقودة من البيانات: {missing}")

    if len(df) < 50:
        raise ValueError("عدد الشموع غير كافٍ لحساب المؤشرات (الحد الأدنى 50 شمعة).")

    data = df.copy()
    close = data["close"]
    high = data["high"]
    low = data["low"]
    volume = data["volume"]

    # 1. المتوسطات المتحركة الأسية (EMA)
    data["ema_20"] = close.ewm(span=20, adjust=False).mean()
    data["ema_50"] = close.ewm(span=50, adjust=False).mean()
    data["ema_200"] = close.ewm(span=200, adjust=False).mean()

    # 2. مؤشر القوة النسبية (RSI 14) بطريقة Wilder القياسية
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    data["rsi_14"] = 100.0 - (100.0 / (1.0 + rs))
    data["rsi_14"] = data["rsi_14"].fillna(100.0)

    # 3. مؤشر الماكد (MACD 12, 26, 9)
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    data["macd"] = ema_12 - ema_26
    data["macd_signal"] = data["macd"].ewm(span=9, adjust=False).mean()
    data["macd_hist"] = data["macd"] - data["macd_signal"]

    # 4. متوسط المدى الحقيقي (ATR 14) لقياس التذبذب ووقف الخسارة
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    data["atr_14"] = true_range.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()

    # 5. نسبة السيولة الحالية مقارنة بمتوسط آخر 20 شمعة
    vol_sma_20 = volume.rolling(window=20, min_periods=1).mean()
    data["volume_ratio"] = volume / vol_sma_20.replace(0.0, np.nan)

    return data