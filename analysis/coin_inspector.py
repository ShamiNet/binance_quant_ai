from datetime import datetime
import inspect
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import ccxt.async_support as ccxt_async
import numpy as np
import pandas as pd

import ai.features as ai_features
from ai.predictor import SpotAIPredictor
from analysis.quant_filters import QuantExpertFilters
from config.settings import Settings
from core.logger import get_logger
from data.binance_client import BinanceDataClient

logger = get_logger("coin_inspector")


def _resolve_feature_extractor() -> Optional[Callable[..., pd.DataFrame]]:
    """اكتشاف دالة استخراج المؤشرات داخل ai.features أياً كان اسمها."""
    candidate_names = [
        "extract_features",
        "build_features",
        "create_features",
        "add_features",
        "compute_features",
        "generate_features",
        "prepare_features",
    ]
    for name in candidate_names:
        fn = getattr(ai_features, name, None)
        if callable(fn):
            return fn
    for name, obj in inspect.getmembers(ai_features, inspect.isfunction):
        if "feature" in name.lower() and not name.startswith("_"):
            return obj
    return None


class CoinInspector:
    """
    الفاحص التفصيلي للعملة الواحدة:
    - يدعم الفريمات القياسية (1m, 5m, 15m, 1h, 4h, 1d) وفريمات الثواني (1s, 5s, 15s, 30s)
    - يدمج تنبؤات LightGBM مع فلاتر الخبراء الكمية (حماية القمم + كشف القيعان + MTF + Order Flow)
    """

    SECOND_TIMEFRAMES = {"1s": "1s", "5s": "5s", "15s": "15s", "30s": "30s"}
    MTF_TIMEFRAMES = ["1m", "15m", "1h", "4h"]

    def __init__(
        self,
        client: Optional[BinanceDataClient] = None,
        predictor: Optional[SpotAIPredictor] = None,
        min_ai_confidence: Optional[float] = None,
        **kwargs: Any,
    ) -> None:
        self.client = client
        self.predictor = predictor
        self.default_min_ai_confidence = min_ai_confidence
        self.filters = QuantExpertFilters()
        self._mtf_cache: Dict[str, Tuple[float, Dict[str, pd.DataFrame]]] = {}
        self._mtf_cache_ttl = 8.0

    def _get_predictor(self, timeframe: str) -> SpotAIPredictor:
        if self.predictor is not None and getattr(self.predictor, "timeframe", None) == timeframe:
            return self.predictor
        model_tf = "1m" if timeframe in self.SECOND_TIMEFRAMES else timeframe
        return SpotAIPredictor(timeframe=model_tf)

    def _iter_client_targets(self) -> List[Any]:
        targets: List[Any] = []
        if self.client is None:
            return targets
        targets.append(self.client)
        try:
            for val in vars(self.client).values():
                if val is not None and not isinstance(val, (str, int, float, bool, list, dict, tuple)):
                    if val not in targets:
                        targets.append(val)
        except Exception:
            pass
        return targets

    async def _raw_fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        limit: int = 160,
        since: Optional[int] = None,
    ) -> Any:
        candidate_methods = [
            "fetch_ohlcv",
            "fetch_ohlcv_df",
            "get_ohlcv",
            "get_ohlcv_df",
            "fetch_candles",
            "get_candles",
            "fetch_klines",
            "get_klines",
            "fetch_historical_ohlcv",
        ]

        for target in self._iter_client_targets():
            for method_name in candidate_methods:
                fn = getattr(target, method_name, None)
                if not callable(fn):
                    continue
                try:
                    sig = inspect.signature(fn)
                    params = sig.parameters
                    kwargs: Dict[str, Any] = {}
                    if "symbol" in params:
                        kwargs["symbol"] = symbol
                    if "timeframe" in params:
                        kwargs["timeframe"] = timeframe
                    if "limit" in params:
                        kwargs["limit"] = limit
                    if since is not None and "since" in params:
                        kwargs["since"] = since

                    if kwargs:
                        res = fn(**kwargs)
                    else:
                        res = (
                            fn(symbol, timeframe, since, limit)
                            if since is not None
                            else fn(symbol, timeframe, limit)
                        )
                    if inspect.isawaitable(res):
                        res = await res
                    if res is not None:
                        return res
                except Exception:
                    continue

        temp_exchange = ccxt_async.binance({"enableRateLimit": True})
        try:
            return await temp_exchange.fetch_ohlcv(
                symbol, timeframe=timeframe, since=since, limit=limit
            )
        finally:
            await temp_exchange.close()

    @staticmethod
    def _to_ohlcv_df(raw: Any) -> pd.DataFrame:
        if isinstance(raw, pd.DataFrame):
            df = raw.copy()
            if "timestamp" not in df.columns:
                if isinstance(df.index, pd.DatetimeIndex):
                    df["timestamp"] = (df.index.astype("int64") // 10**6)
                else:
                    df["timestamp"] = np.arange(len(df)) * 60000
            return df.reset_index(drop=True)

        if not raw:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])

        cols = ["timestamp", "open", "high", "low", "close", "volume"]
        rows = [r[:6] for r in raw if len(r) >= 6]
        return pd.DataFrame(rows, columns=cols)

    async def _fetch_ohlcv_df(self, symbol: str, timeframe: str, limit: int = 160) -> pd.DataFrame:
        if timeframe in self.SECOND_TIMEFRAMES:
            raw_1_obj = await self._raw_fetch_ohlcv(symbol=symbol, timeframe="1s", limit=1000)
            df_1 = self._to_ohlcv_df(raw_1_obj)

            df_0 = pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
            if len(df_1) > 0:
                end_ms_batch1 = int(df_1["timestamp"].iloc[0]) - 1000
                try:
                    since_ms = end_ms_batch1 - (1000 * 1000)
                    raw_0_obj = await self._raw_fetch_ohlcv(
                        symbol=symbol, timeframe="1s", limit=1000, since=since_ms
                    )
                    df_0 = self._to_ohlcv_df(raw_0_obj)
                except Exception:
                    pass

            df_1s = pd.concat([df_0, df_1], ignore_index=True)
            if len(df_1s) == 0:
                raise ValueError(f"تعذر جلب بيانات الثواني للعملة {symbol}")

            df_1s = df_1s.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
            df_1s["dt"] = pd.to_datetime(df_1s["timestamp"], unit="ms", utc=True)
            df_1s = df_1s.set_index("dt")

            if timeframe == "1s":
                resampled = df_1s[["open", "high", "low", "close", "volume"]].tail(limit).copy()
                resampled["timestamp"] = (resampled.index.astype("int64") // 10**6)
                return resampled.reset_index(drop=True)

            rule = self.SECOND_TIMEFRAMES[timeframe]
            resampled = (
                df_1s.resample(rule)
                .agg(
                    {
                        "open": "first",
                        "high": "max",
                        "low": "min",
                        "close": "last",
                        "volume": "sum",
                    }
                )
                .dropna()
            )
            resampled["timestamp"] = (resampled.index.astype("int64") // 10**6)
            return resampled.tail(limit).reset_index(drop=True)

        raw = await self._raw_fetch_ohlcv(symbol=symbol, timeframe=timeframe, limit=limit)
        df = self._to_ohlcv_df(raw)
        if len(df) == 0:
            raise ValueError(f"لا توجد بيانات شموع للعملة {symbol} على فريم {timeframe}")
        return df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    async def _fetch_mtf_frames(
        self,
        symbol: str,
        current_tf: str,
        current_df: pd.DataFrame,
    ) -> Dict[str, pd.DataFrame]:
        now = time.time()
        cached = self._mtf_cache.get(symbol)
        if cached and (now - cached[0]) < self._mtf_cache_ttl:
            frames = dict(cached[1])
            if current_tf in self.MTF_TIMEFRAMES:
                frames[current_tf] = current_df
            return frames

        frames: Dict[str, pd.DataFrame] = {}
        for tf in self.MTF_TIMEFRAMES:
            if tf == current_tf and len(current_df) >= 35:
                frames[tf] = current_df
                continue
            try:
                raw = await self._raw_fetch_ohlcv(symbol=symbol, timeframe=tf, limit=65)
                tf_df = self._to_ohlcv_df(raw)
                if len(tf_df) > 0:
                    frames[tf] = tf_df
            except Exception as exc:
                logger.debug(f"تعذر جلب فريم MTF {tf} للعملة {symbol}: {exc}")

        self._mtf_cache[symbol] = (now, frames)
        return frames

    async def _fetch_order_book_safe(self, symbol: str, limit: int = 25) -> Optional[Dict[str, Any]]:
        for target in self._iter_client_targets():
            for method_name in ("fetch_order_book", "get_order_book"):
                fn = getattr(target, method_name, None)
                if not callable(fn):
                    continue
                try:
                    res = fn(symbol, limit=limit)
                    if inspect.isawaitable(res):
                        res = await res
                    if isinstance(res, dict):
                        return res
                except Exception:
                    continue

        temp_exchange = ccxt_async.binance({"enableRateLimit": True})
        try:
            return await temp_exchange.fetch_order_book(symbol, limit=limit)
        except Exception as exc:
            logger.debug(f"تعذر جلب دفتر الأوامر للعملة {symbol}: {exc}")
            return None
        finally:
            await temp_exchange.close()

    def _add_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        close = out["close"].astype(float)
        high = out["high"].astype(float)
        low = out["low"].astype(float)
        volume = out["volume"].astype(float)

        out["ema20"] = close.ewm(span=20, adjust=False).mean()
        out["ema50"] = close.ewm(span=50, adjust=False).mean()

        delta = close.diff()
        gain = delta.clip(lower=0.0)
        loss = -delta.clip(upper=0.0)
        avg_gain = gain.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0.0, np.nan)
        out["rsi"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        out["macd"] = ema12 - ema26
        out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()
        out["macd_hist"] = out["macd"] - out["macd_signal"]

        tr = pd.concat(
            [
                high - low,
                (high - close.shift(1)).abs(),
                (low - close.shift(1)).abs(),
            ],
            axis=1,
        ).max(axis=1)
        out["atr"] = tr.rolling(14).mean().bfill().fillna(close * 0.005)
        out["vol_ma20"] = volume.rolling(20).mean().bfill().replace(0.0, 1.0)
        out["vol_ratio"] = (volume / out["vol_ma20"]).fillna(1.0)
        return out

    def _build_feature_dataframe(
        self, df: pd.DataFrame, btc_df: Optional[pd.DataFrame]
    ) -> Optional[pd.DataFrame]:
        extractor = _resolve_feature_extractor()
        if extractor is None:
            return None
        sig = inspect.signature(extractor)
        if "btc_df" in sig.parameters:
            return extractor(df, btc_df=btc_df)
        return extractor(df)

    async def _compute_ai_probs(self, df: pd.DataFrame, symbol: str, timeframe: str) -> List[float]:
        predictor = self._get_predictor(timeframe)
        n = len(df)
        probs = [0.5] * n

        models_list = getattr(predictor, "models", None)
        if not models_list and getattr(predictor, "model", None) is not None:
            models_list = [getattr(predictor, "model")]

        if models_list:
            try:
                btc_df = None
                if symbol != "BTC/USDT":
                    try:
                        btc_tf = "1m" if timeframe in self.SECOND_TIMEFRAMES else timeframe
                        btc_raw = await self._raw_fetch_ohlcv(
                            symbol="BTC/USDT", timeframe=btc_tf, limit=max(n, 120)
                        )
                        parsed_btc = self._to_ohlcv_df(btc_raw)
                        if len(parsed_btc) > 0:
                            btc_df = parsed_btc
                    except Exception:
                        btc_df = None

                feat_df = self._build_feature_dataframe(df, btc_df=btc_df)
                if feat_df is not None and len(feat_df) > 0:
                    model_cols = (
                        getattr(predictor, "feature_columns", None)
                        or getattr(predictor, "features", None)
                        or list(feat_df.columns)
                    )
                    for col in model_cols:
                        if col not in feat_df.columns:
                            feat_df[col] = 0.0
                    X = feat_df[model_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
                    preds = [m.predict_proba(X)[:, 1] for m in models_list]
                    avg_preds = np.mean(preds, axis=0)
                    offset = n - len(avg_preds)
                    for i, p in enumerate(avg_preds):
                        if 0 <= offset + i < n:
                            probs[offset + i] = float(np.clip(p, 0.01, 0.99))
                    return probs
            except Exception as exc:
                logger.warning(f"استخدام التقييم الهجين بسبب تعذر التنبؤ الدفعي: {exc}")

        for i in range(n):
            c = float(df["close"].iloc[i])
            e20 = float(df["ema20"].iloc[i])
            e50 = float(df["ema50"].iloc[i])
            rsi = float(df["rsi"].iloc[i])
            mh = float(df["macd_hist"].iloc[i])
            score = 0.50
            if c > e20:
                score += 0.07
            if e20 > e50:
                score += 0.07
            if 48 <= rsi <= 68:
                score += 0.06
            elif rsi > 75:
                score -= 0.08
            if mh > 0:
                score += 0.05
            probs[i] = float(np.clip(score, 0.05, 0.95))
        return probs

    async def inspect(
        self,
        symbol: str,
        timeframe: str = "1h",
        min_ai_confidence: Optional[float] = None,
    ) -> Dict[str, Any]:
        symbol = symbol.upper().strip()
        if "/" not in symbol:
            symbol = f"{symbol}/USDT"

        fetch_limit = 160 if timeframe not in self.SECOND_TIMEFRAMES else 110
        df = await self._fetch_ohlcv_df(symbol=symbol, timeframe=timeframe, limit=fetch_limit)
        if len(df) < 35:
            raise ValueError(f"عدد الشموع المتاح ({len(df)}) غير كافٍ للتحليل الفني")

        df = self._add_indicators(df)
        ai_probs = await self._compute_ai_probs(df, symbol=symbol, timeframe=timeframe)
        df["ai_prob"] = ai_probs

        predictor = self._get_predictor(timeframe)
        default_thresh = float(
            getattr(
                predictor,
                "threshold",
                getattr(predictor, "optimal_threshold", getattr(Settings, "AI_CONFIDENCE_THRESHOLD", 0.62)),
            )
        )
        effective_min_conf = (
            min_ai_confidence if min_ai_confidence is not None else self.default_min_ai_confidence
        )
        threshold = float(effective_min_conf) if effective_min_conf is not None else default_thresh
        if threshold > 1.0:
            threshold = threshold / 100.0

        signals: List[str] = ["HOLD"] * len(df)
        in_position = False
        entry_price = 0.0
        sl_price = 0.0
        tp1_price = 0.0
        trades_pnl: List[float] = []
        filtered_count = 0
        bottoms_count = 0

        for i in range(25, len(df)):
            c = float(df["close"].iloc[i])
            h = float(df["high"].iloc[i])
            l = float(df["low"].iloc[i])
            atr = float(df["atr"].iloc[i])
            prob = float(df["ai_prob"].iloc[i])
            e20 = float(df["ema20"].iloc[i])

            if in_position:
                if l <= sl_price:
                    pnl_pct = ((sl_price - entry_price) / entry_price) * 100.0 - 0.2
                    trades_pnl.append(pnl_pct)
                    signals[i] = "SELL_SL"
                    in_position = False
                elif h >= tp1_price:
                    pnl_pct = ((tp1_price - entry_price) / entry_price) * 100.0 - 0.2
                    trades_pnl.append(pnl_pct)
                    signals[i] = "SELL_TP"
                    in_position = False
                elif prob < (threshold - 0.14) and c < e20:
                    pnl_pct = ((c - entry_price) / entry_price) * 100.0 - 0.2
                    trades_pnl.append(pnl_pct)
                    signals[i] = "SELL"
                    in_position = False
            else:
                if prob >= threshold and c >= e20 * 0.996:
                    anti_top = self.filters.evaluate_anti_top(
                        df=df,
                        idx=i,
                        recent_signals=signals[max(0, i - 4) : i],
                    )
                    if anti_top["blocked"]:
                        signals[i] = "FILTERED"
                        filtered_count += 1
                    else:
                        signals[i] = "BUY"
                        in_position = True
                        entry_price = c
                        sl_price = c - (1.8 * atr)
                        tp1_price = c + (2.4 * atr)

            # وسم شموع القيعان الارتدادية (BOTTOM) إذا لم تُوسم بإشارة شراء/بيع/قمة
            if signals[i] == "HOLD":
                recent_window = signals[max(0, i - 2) : i]
                if "BOTTOM" not in recent_window:
                    bottom_eval = self.filters.evaluate_bottom_zone(df=df, idx=i)
                    if bottom_eval["is_bottom"]:
                        signals[i] = "BOTTOM"
                        bottoms_count += 1

        df["signal"] = signals

        regime_info = self.filters.classify_market_regime(df)
        anti_top_now = self.filters.evaluate_anti_top(
            df=df,
            idx=len(df) - 1,
            recent_signals=signals[-4:-1],
        )
        bottom_now = self.filters.evaluate_bottom_zone(
            df=df,
            idx=len(df) - 1,
        )
        has_div, div_reason = self.filters.detect_bearish_divergence(df, lookback=24)
        has_bull_div, bull_div_reason = self.filters.detect_bullish_divergence(df, lookback=24)

        mtf_frames = await self._fetch_mtf_frames(symbol=symbol, current_tf=timeframe, current_df=df)
        mtf_consensus = self.filters.evaluate_mtf_consensus(mtf_frames)

        order_book = await self._fetch_order_book_safe(symbol=symbol, limit=25)
        order_flow = self.filters.analyze_order_book_and_delta(order_book=order_book, df=df, levels=20)

        last = df.iloc[-1]
        last_close = float(last["close"])
        last_atr = float(last["atr"])
        last_prob = float(last["ai_prob"])
        last_sig = str(last["signal"])

        final_signal = last_sig
        if final_signal in {"HOLD", "BOTTOM"} and last_prob >= threshold and not anti_top_now["blocked"]:
            final_signal = "BUY"

        if final_signal == "BUY" and mtf_consensus["mtf_consensus_pct"] < 35.0:
            anti_top_now["blocked"] = True
            anti_top_now["reasons"].append(
                f"إجماع الفريمات الأعلى هابط ({mtf_consensus['mtf_consensus_pct']}%)"
            )
            final_signal = "FILTERED"

        if final_signal == "HOLD" and bottom_now["is_bottom"]:
            final_signal = "BOTTOM"

        calc_entry = entry_price if in_position else last_close
        calc_sl = sl_price if in_position else round(last_close - 1.8 * last_atr, 8)
        calc_tp1 = tp1_price if in_position else round(last_close + 2.4 * last_atr, 8)
        calc_tp2 = round(last_close + 3.8 * last_atr, 8)

        time_fmt = "%H:%M:%S" if timeframe in self.SECOND_TIMEFRAMES else "%m-%d %H:%M"
        chart_df = df.tail(90)
        candles: List[Dict[str, Any]] = []
        for _, row in chart_df.iterrows():
            ts_ms = int(row["timestamp"])
            dt_str = datetime.fromtimestamp(ts_ms / 1000.0).strftime(time_fmt)
            candles.append(
                {
                    "timestamp": ts_ms,
                    "time": dt_str,
                    "open": float(row["open"]),
                    "high": float(row["high"]),
                    "low": float(row["low"]),
                    "close": float(row["close"]),
                    "volume": float(row["volume"]),
                    "ema20": float(row["ema20"]),
                    "ema50": float(row["ema50"]),
                    "rsi": float(row["rsi"]),
                    "ai_prob": float(row["ai_prob"]),
                    "signal": str(row["signal"]),
                }
            )

        wins = [p for p in trades_pnl if p > 0]
        total_trades = len(trades_pnl)
        win_rate = round((len(wins) / total_trades) * 100.0, 1) if total_trades > 0 else 0.0
        net_pnl = round(sum(trades_pnl), 2)

        expert_filters: Dict[str, Any] = {
            "anti_top_blocked": bool(anti_top_now["blocked"]),
            "anti_top_reasons": anti_top_now["reasons"],
            "bottom_detected": bool(bottom_now["is_bottom"]),
            "bottom_reasons": bottom_now["reasons"],
            "bottoms_count": bottoms_count,
            "bearish_divergence": has_div,
            "bearish_divergence_reason": div_reason,
            "bullish_divergence": has_bull_div,
            "bullish_divergence_reason": bull_div_reason,
            "market_regime": regime_info["regime"],
            "market_regime_ar": regime_info["label_ar"],
            "trend_direction": regime_info["trend_direction"],
            "regime_strength": regime_info.get("strength_score", 0.0),
            "filtered_signals_count": filtered_count,
            "mtf_consensus": mtf_consensus,
            "order_flow": order_flow,
        }

        has_models = bool(getattr(predictor, "models", None) or getattr(predictor, "model", None))

        return {
            "symbol": symbol,
            "timeframe": timeframe,
            "price": last_close,
            "signal": final_signal,
            "ai_confidence": round(last_prob * 100.0, 2),
            "ai_threshold": round(threshold * 100.0, 2),
            "model_loaded": has_models,
            "entry_price": round(calc_entry, 8),
            "stop_loss": round(calc_sl, 8),
            "take_profit_1": round(calc_tp1, 8),
            "take_profit_2": round(calc_tp2, 8),
            "indicators": {
                "rsi": round(float(last["rsi"]), 2),
                "ema20": round(float(last["ema20"]), 8),
                "ema50": round(float(last["ema50"]), 8),
                "macd": round(float(last["macd"]), 6),
                "macd_signal": round(float(last["macd_signal"]), 6),
                "macd_hist": round(float(last["macd_hist"]), 6),
                "atr": round(last_atr, 8),
                "vol_ratio": round(float(last["vol_ratio"]), 2),
            },
            "expert_filters": expert_filters,
            "backtest": {
                "total_trades": total_trades,
                "win_rate": win_rate,
                "net_pnl_pct": net_pnl,
                "filtered_tops": filtered_count,
            },
            "candles": candles,
        }

    async def inspect_coin(
        self,
        raw_symbol: Optional[str] = None,
        symbol: Optional[str] = None,
        timeframe: str = "1h",
        min_ai_confidence: Optional[float] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        target_symbol = raw_symbol or symbol or "SOL/USDT"
        return await self.inspect(
            symbol=target_symbol,
            timeframe=timeframe,
            min_ai_confidence=min_ai_confidence,
        )