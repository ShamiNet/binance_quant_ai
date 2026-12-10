from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from ai.predictor import SpotAIPredictor
from analysis.indicators import add_technical_indicators
from core.logger import get_logger
from data.binance_client import BinanceDataClient

logger = get_logger(__name__)


@dataclass(frozen=True)
class SpotSignal:
    symbol: str
    timeframe: str
    candle_time: datetime
    entry_price: float
    stop_loss: float
    take_profit_1: float
    take_profit_2: float
    risk_pct: float
    reward_pct: float
    rsi_14: float
    volume_ratio: float
    ai_confidence_pct: float | None
    reasons: list[str]


class SpotMarketScanner:
    """ماسح سوق بايننس الفوري (Spot) المدعوم بالتحليل الفني والذكاء الاصطناعي."""

    def __init__(
        self,
        client: BinanceDataClient,
        predictor: SpotAIPredictor | None = None,
        min_ai_confidence: float | None = None,
    ) -> None:
        self.client = client
        self.predictor = predictor
        if min_ai_confidence is not None:
            self.min_ai_confidence = float(min_ai_confidence)
        elif predictor is not None and predictor.optimal_threshold_pct is not None:
            self.min_ai_confidence = float(predictor.optimal_threshold_pct)
        else:
            self.min_ai_confidence = 42.0

    def evaluate_dataframe(
        self,
        symbol: str,
        timeframe: str,
        df: pd.DataFrame,
        btc_df: pd.DataFrame | None = None,
    ) -> SpotSignal | None:
        enriched = add_technical_indicators(df)

        closed = enriched.iloc[-2]
        prev = enriched.iloc[-3]

        close_price = float(closed["close"])
        ema_20 = float(closed["ema_20"])
        ema_50 = float(closed["ema_50"])
        ema_200 = float(closed["ema_200"])
        rsi = float(closed["rsi_14"])
        macd_hist = float(closed["macd_hist"])
        prev_macd_hist = float(prev["macd_hist"])
        atr = float(closed["atr_14"])
        vol_ratio = float(closed["volume_ratio"])

        if atr <= 0 or close_price <= 0:
            return None

        reasons: list[str] = []

        if not (close_price > ema_50 and ema_20 > ema_50):
            return None

        if close_price > ema_200:
            reasons.append("اتجاه عام صاعد قوي (السعر فوق EMA 200 و EMA 50)")
        else:
            reasons.append("تعافي صاعد متوسط المدى (السعر و EMA 20 فوق EMA 50)")

        if not (45.0 <= rsi <= 68.0):
            return None
        reasons.append(f"مؤشر القوة النسبية RSI متوازن ({rsi:.1f})")

        if not (macd_hist > 0 and macd_hist > prev_macd_hist):
            return None
        reasons.append("زخم MACD إيجابي ومتصاعد")

        if vol_ratio < 1.05:
            return None
        reasons.append(f"تدفق سيولة أعلى من المتوسط ({vol_ratio:.2f}x)")

        ai_score: float | None = None
        if self.predictor is not None and self.predictor.is_ready:
            ai_score = self.predictor.predict_probability(df, btc_df=btc_df)
            if ai_score is not None:
                if ai_score < self.min_ai_confidence:
                    logger.info(
                        "تم استبعاد %s فنياً لأن تقييم الذكاء الاصطناعي (%.1f%%) أقل من الحد (%.1f%%).",
                        symbol,
                        ai_score,
                        self.min_ai_confidence,
                    )
                    return None
                reasons.append(f"تقييم الذكاء الاصطناعي المجمّع للنجاح: {ai_score:.1f}%")

        stop_loss = close_price - (1.5 * atr)
        take_profit_1 = close_price + (2.0 * atr)
        take_profit_2 = close_price + (3.5 * atr)

        risk_pct = ((close_price - stop_loss) / close_price) * 100.0
        reward_pct = ((take_profit_1 - close_price) / close_price) * 100.0

        return SpotSignal(
            symbol=symbol,
            timeframe=timeframe,
            candle_time=closed.name.to_pydatetime(),
            entry_price=close_price,
            stop_loss=stop_loss,
            take_profit_1=take_profit_1,
            take_profit_2=take_profit_2,
            risk_pct=risk_pct,
            reward_pct=reward_pct,
            rsi_14=rsi,
            volume_ratio=vol_ratio,
            ai_confidence_pct=ai_score,
            reasons=reasons,
        )

    async def scan_market(
        self,
        timeframe: str,
        top_n: int = 25,
        min_quote_volume: float = 15_000_000.0,
    ) -> list[SpotSignal]:
        liquid_coins = await self.client.get_top_liquid_symbols(
            limit=top_n,
            min_quote_volume=min_quote_volume,
        )

        # سحب شموع البيتكوين المرجعية أولاً لحساب سياق السوق العام
        btc_df: pd.DataFrame | None = None
        try:
            btc_df = await self.client.fetch_historical_ohlcv(
                symbol="BTC/USDT",
                timeframe=timeframe,
                limit=250,
            )
        except Exception as exc:
            logger.warning("تعذر جلب السياق المرجعي للبيتكوين: %s", exc)

        signals: list[SpotSignal] = []
        for coin in liquid_coins:
            symbol = coin["symbol"]
            try:
                df = (
                    btc_df
                    if (symbol == "BTC/USDT" and btc_df is not None)
                    else await self.client.fetch_historical_ohlcv(
                        symbol=symbol,
                        timeframe=timeframe,
                        limit=250,
                    )
                )
                signal = self.evaluate_dataframe(
                    symbol=symbol,
                    timeframe=timeframe,
                    df=df,
                    btc_df=btc_df,
                )
                if signal is not None:
                    signals.append(signal)
                await asyncio.sleep(0.15)
            except Exception as exc:
                logger.warning("تعذر فحص العملة %s: %s", symbol, exc)

        signals.sort(
            key=lambda s: (s.ai_confidence_pct or 0.0, s.volume_ratio),
            reverse=True,
        )
        return signals