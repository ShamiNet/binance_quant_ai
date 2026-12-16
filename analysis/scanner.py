from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any

import ccxt.async_support as ccxt_async
import pandas as pd

from ai.predictor import SpotAIPredictor
from analysis.indicators import add_technical_indicators
from analysis.quant_filters import QuantExpertFilters
from analysis.decision_contract import fresh_closed_frame, passes_mtf
from core.logger import get_logger
from strategy.resolver import resolve_strategy, protection_levels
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
    strategy_revision: int = 0


class SpotMarketScanner:
    """ماسح سوق بايننس الفوري (Spot) المدعوم بالتحليل الفني والذكاء الاصطناعي وفلاتر الخبراء."""

    def __init__(
        self,
        client: BinanceDataClient,
        predictor: SpotAIPredictor | None = None,
        min_ai_confidence: float | None = None,
    ) -> None:
        self.client = client
        self.predictor = predictor
        self.expert_filters = QuantExpertFilters()
        if min_ai_confidence is not None:
            self.min_ai_confidence = float(min_ai_confidence)
        elif predictor is not None and getattr(predictor, "optimal_threshold_pct", None) is not None:
            self.min_ai_confidence = float(predictor.optimal_threshold_pct)
        else:
            self.min_ai_confidence = 42.0

        # توحيد المقياس إلى نسبة مئوية (0 - 100) إذا مُرِّر ككسر عشري
        if 0.0 < self.min_ai_confidence <= 1.0:
            self.min_ai_confidence *= 100.0

    def evaluate_dataframe(
        self,
        symbol: str,
        timeframe: str,
        df: pd.DataFrame,
        btc_df: pd.DataFrame | None = None,
        *, closed_only: bool = False,
    ) -> SpotSignal | None:
        if df is None or len(df) < 55:
            return None

        params = resolve_strategy(symbol, timeframe, dict(
            min_ai_confidence=self.min_ai_confidence, sl_mult=1.5, tp_mult=2.))
        if params["revision"] and not getattr(self.predictor, "is_ready", False):
            return None
        enriched = add_technical_indicators(df)

        offset = 1 if closed_only else 2
        closed = enriched.iloc[-offset]
        prev = enriched.iloc[-offset - 1]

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

        # فلتر الخبراء (المرحلة 1): حظر الدخول عند القمم والانحراف السلبي على الشمعة المغلقة
        closed_window = (enriched if closed_only else enriched.iloc[:-1]).copy()
        if "rsi" not in closed_window.columns and "rsi_14" in closed_window.columns:
            closed_window["rsi"] = closed_window["rsi_14"]

        anti_top = self.expert_filters.evaluate_anti_top(df=closed_window)
        if anti_top["blocked"]:
            logger.info(
                "تم استبعاد %s بواسطة فلتر حماية القمم (Anti-Top): %s",
                symbol,
                " | ".join(anti_top["reasons"]),
            )
            return None

        regime_info = self.expert_filters.classify_market_regime(closed_window)
        reasons.append(f"بيئة السوق: {regime_info['label_ar']}")

        ai_score: float | None = None
        if self.predictor is not None and self.predictor.is_ready:
            ai_score = (self.predictor.predict_probability(df, btc_df=btc_df, closed_only=True)
                        if closed_only else self.predictor.predict_probability(df, btc_df=btc_df))
            if ai_score is not None:
                if ai_score < params["min_ai_confidence"]:
                    logger.info(
                        "تم استبعاد %s فنياً لأن تقييم الذكاء الاصطناعي (%.1f%%) أقل من الحد (%.1f%%).",
                        symbol,
                        ai_score,
                        params["min_ai_confidence"],
                    )
                    return None
                reasons.append(f"تقييم الذكاء الاصطناعي المجمّع للنجاح: {ai_score:.1f}%")

        if params['revision'] and ai_score is None:
            return None
        try:
            stop_loss, take_profit_1, take_profit_2 = protection_levels(close_price, atr, params)
        except ValueError:
            return None

        risk_pct = ((close_price - stop_loss) / close_price) * 100.0
        reward_pct = ((take_profit_1 - close_price) / close_price) * 100.0

        candle_dt = (
            closed.name.to_pydatetime()
            if hasattr(closed.name, "to_pydatetime")
            else datetime.now()
        )

        return SpotSignal(
            symbol=symbol,
            timeframe=timeframe,
            candle_time=candle_dt,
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
            strategy_revision=params["revision"],
        )

    async def _verify_mtf(self, signal: SpotSignal, df: pd.DataFrame) -> SpotSignal | None:
        frames = {}
        for tf in ("1m", "15m", "1h", "4h"):
            try:
                raw = df if tf == signal.timeframe else await self.client.fetch_historical_ohlcv(
                    symbol=signal.symbol, timeframe=tf, limit=65)
                frames[tf] = fresh_closed_frame(raw, tf)
            except Exception as exc:
                logger.debug("MTF %s %s unavailable: %s", signal.symbol, tf, exc)
        consensus = self.expert_filters.evaluate_mtf_consensus(frames)
        if not passes_mtf(consensus, 35.0):
            return None
        return replace(signal, reasons=signal.reasons + [
            f"إجماع الفريمات: {consensus['mtf_consensus_pct']:.1f}%"])

    async def _verify_order_book_liquidity(
        self,
        exchange: Any,
        signal: SpotSignal,
        df: pd.DataFrame,
    ) -> SpotSignal | None:
        """التحقق من عمق سجل الطلبات (Order Book) للعملات المرشحة واستبعاد الضغط البيعي الحاد."""
        try:
            order_book = await exchange.fetch_order_book(signal.symbol, limit=20)
            bids, asks = order_book.get("bids"), order_book.get("asks")
            if not bids or not asks:
                return None
            for side in (bids[:20], asks[:20]):
                for price, quantity, *_ in side:
                    if not all(math.isfinite(float(v)) and float(v) > 0 for v in (price, quantity)):
                        return None
            if float(bids[0][0]) >= float(asks[0][0]):
                return None
            flow = self.expert_filters.analyze_order_book_and_delta(
                order_book=order_book,
                df=df,
                levels=20,
            )
            if flow["flow_bias"] == "STRONG_SELL_FLOW" or flow["imbalance_pct"] <= -18.0:
                logger.info(
                    "تم استبعاد %s بسبب ضغط بيعي كثيف في دفتر الأوامر (Imbalance: %.1f%%)",
                    signal.symbol,
                    flow["imbalance_pct"],
                )
                return None

            updated_reasons = list(signal.reasons) + [
                f"سيولة دفتر الأوامر: {flow['flow_label_ar']} (Bid/Ask: {flow['bid_ask_ratio']}x)"
            ]
            return replace(signal, reasons=updated_reasons)
        except Exception as exc:
            logger.debug("تعذر فحص دفتر الأوامر لـ %s: %s", signal.symbol, exc)
            return None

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
            btc_df = fresh_closed_frame(btc_df, timeframe)
        except Exception as exc:
            btc_df = None
            logger.warning("تعذر جلب السياق المرجعي للبيتكوين: %s", exc)

        signals: list[SpotSignal] = []
        ob_exchange = ccxt_async.binance({"enableRateLimit": True})
        try:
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
                    df = fresh_closed_frame(df, timeframe)
                    signal = self.evaluate_dataframe(
                        symbol=symbol,
                        timeframe=timeframe,
                        df=df,
                        btc_df=btc_df,
                        closed_only=True,
                    )
                    if signal is not None:
                        signal = await self._verify_mtf(signal, df)
                    if signal is not None:
                        verified_signal = await self._verify_order_book_liquidity(
                            exchange=ob_exchange,
                            signal=signal,
                            df=df,
                        )
                        if verified_signal is not None:
                            signals.append(verified_signal)
                    await asyncio.sleep(0.15)
                except Exception as exc:
                    logger.warning("تعذر فحص العملة %s: %s", symbol, exc)
        finally:
            await ob_exchange.close()

        signals.sort(
            key=lambda s: (s.ai_confidence_pct or 0.0, s.volume_ratio),
            reverse=True,
        )
        return signals

    async def scan_top_coins(
        self,
        timeframe: str,
        top_n: int = 25,
        min_quote_volume: float = 15_000_000.0,
    ) -> list[SpotSignal]:
        """اسم بديل متوافق مع مسار /scanner/run في الخادم."""
        return await self.scan_market(
            timeframe=timeframe,
            top_n=top_n,
            min_quote_volume=min_quote_volume,
        )