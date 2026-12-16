from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


class QuantExpertFilters:
    """
    فلاتر الخبراء الكمية:
    - المرحلة 1: Anti-Top Protection, Bottom Detection, RSI Divergence, Market Regime
    - المرحلة 2: Multi-Timeframe (MTF) Consensus & Order Book / Volume Delta Analysis
    """

    @staticmethod
    def _compute_ema(series: pd.Series, span: int) -> pd.Series:
        return series.ewm(span=span, adjust=False).mean()

    @staticmethod
    def _compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
        delta = series.diff()
        gain = delta.clip(lower=0.0)
        loss = -delta.clip(upper=0.0)
        avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0.0, np.nan)
        rsi = 100.0 - (100.0 / (1.0 + rs))
        return rsi.fillna(50.0)

    def detect_bearish_divergence(
        self,
        df: pd.DataFrame,
        lookback: int = 24,
    ) -> Tuple[bool, str]:
        """كشف الانحراف السلبي (Bearish Divergence) بين قمم السعر وقمم RSI 14."""
        if df is None or len(df) < max(lookback, 20):
            return False, ""

        sub = df.tail(lookback).copy()
        closes = sub["close"].astype(float).values
        highs = sub["high"].astype(float).values
        rsi = (
            sub["rsi"].astype(float).values
            if "rsi" in sub.columns
            else self._compute_rsi(sub["close"].astype(float), 14).values
        )

        mid = len(sub) // 2
        if mid < 5:
            return False, ""

        first_high_idx = int(np.argmax(highs[:mid]))
        second_high_idx = int(np.argmax(highs[mid:])) + mid

        price_1 = highs[first_high_idx]
        price_2 = highs[second_high_idx]
        rsi_1 = rsi[first_high_idx]
        rsi_2 = rsi[second_high_idx]

        if (
            second_high_idx >= len(sub) - 6
            and price_2 >= price_1 * 1.001
            and rsi_2 < rsi_1 - 3.5
            and rsi_1 >= 60.0
        ):
            return (
                True,
                f"انحراف سلبي RSI Bearish Divergence (قمة سعرية أعلى مقابل هبوط RSI من {rsi_1:.1f} إلى {rsi_2:.1f})",
            )

        if closes[-1] > closes[first_high_idx] and rsi[-1] < rsi_1 - 5.0 and rsi_1 >= 62.0:
            return (
                True,
                f"انحراف سلبي لحظي على الإغلاق (RSI {rsi[-1]:.1f} < {rsi_1:.1f})",
            )

        return False, ""

    def detect_bullish_divergence(
        self,
        df: pd.DataFrame,
        lookback: int = 24,
    ) -> Tuple[bool, str]:
        """كشف الانحراف الإيجابي (Bullish Divergence) بين قيعان السعر وقيعان RSI 14."""
        if df is None or len(df) < max(lookback, 20):
            return False, ""

        sub = df.tail(lookback).copy()
        closes = sub["close"].astype(float).values
        lows = sub["low"].astype(float).values
        rsi = (
            sub["rsi"].astype(float).values
            if "rsi" in sub.columns
            else self._compute_rsi(sub["close"].astype(float), 14).values
        )

        mid = len(sub) // 2
        if mid < 5:
            return False, ""

        first_low_idx = int(np.argmin(lows[:mid]))
        second_low_idx = int(np.argmin(lows[mid:])) + mid

        price_1 = lows[first_low_idx]
        price_2 = lows[second_low_idx]
        rsi_1 = rsi[first_low_idx]
        rsi_2 = rsi[second_low_idx]

        if (
            second_low_idx >= len(sub) - 6
            and price_2 <= price_1 * 0.999
            and rsi_2 > rsi_1 + 3.5
            and rsi_1 <= 42.0
        ):
            return (
                True,
                f"انحراف إيجابي RSI Bullish Divergence (قاع سعري أدنى مقابل صعود RSI من {rsi_1:.1f} إلى {rsi_2:.1f})",
            )

        if closes[-1] < closes[first_low_idx] and rsi[-1] > rsi_1 + 5.0 and rsi_1 <= 38.0:
            return (
                True,
                f"انحراف إيجابي لحظي على الإغلاق (RSI {rsi[-1]:.1f} > {rsi_1:.1f})",
            )

        return False, ""

    def evaluate_bottom_zone(
        self,
        df: pd.DataFrame,
        idx: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        رصد مناطق القيعان السعرية والدعوم المحتملة للارتداد:
        1. التواجد في أدنى 12% من نطاق 24 شمعة مع تشبع بيعي RSI <= 36 أو شمعة ارتداد صاعدة.
        2. وجود انحراف إيجابي RSI Bullish Divergence.
        3. هبوط حاد ممتد أسفل EMA 20 بأكثر من 2.0 * ATR مع بداية تماسك.
        """
        if df is None or len(df) < 25:
            return {"is_bottom": False, "reasons": []}

        end_idx = len(df) - 1 if idx is None else min(max(idx, 24), len(df) - 1)
        window = df.iloc[: end_idx + 1]
        reasons: List[str] = []

        last_24 = window.tail(24)
        range_high = float(last_24["high"].astype(float).max())
        range_low = float(last_24["low"].astype(float).min())
        current_close = float(window["close"].iloc[-1])
        current_open = float(window["open"].iloc[-1])
        current_low = float(window["low"].iloc[-1])

        close_s = window["close"].astype(float)
        high_s = window["high"].astype(float)
        low_s = window["low"].astype(float)

        rsi_now = (
            float(window["rsi"].iloc[-1])
            if "rsi" in window.columns
            else float(self._compute_rsi(close_s, 14).iloc[-1])
        )
        ema20 = float(self._compute_ema(close_s, 20).iloc[-1])

        span = range_high - range_low
        if span > 0:
            pos_in_range = (current_close - range_low) / span
            if pos_in_range <= 0.12 and (rsi_now <= 36.0 or current_close > current_open):
                reasons.append(
                    f"السعر في منطقة دعم القاع ({pos_in_range * 100:.1f}% من نطاق 24 شمعة | RSI {rsi_now:.1f})"
                )

        tr = pd.concat(
            [
                high_s - low_s,
                (high_s - close_s.shift(1)).abs(),
                (low_s - close_s.shift(1)).abs(),
            ],
            axis=1,
        ).max(axis=1)
        atr = float(tr.rolling(14).mean().iloc[-1])
        if not np.isnan(atr) and atr > 0:
            drop_mult = (ema20 - current_low) / atr
            if drop_mult > 2.0 and current_close >= current_open and rsi_now <= 38.0:
                reasons.append(
                    f"تشبع بيعي وامتداد هابط أسفل EMA20 ({drop_mult:.2f}x ATR) مع بداية ارتداد"
                )

        has_bull_div, bull_div_reason = self.detect_bullish_divergence(window, lookback=24)
        if has_bull_div:
            reasons.append(bull_div_reason)

        return {
            "is_bottom": len(reasons) > 0,
            "reasons": reasons,
        }

    def classify_market_regime(self, df: pd.DataFrame) -> Dict[str, Any]:
        """تصنيف بيئة السوق الحالية إلى TRENDING أو TRANSITIONAL أو RANGING."""
        if df is None or len(df) < 30:
            return {
                "regime": "RANGING",
                "label_ar": "عرضي / بيانات محدودة",
                "trend_direction": "NEUTRAL",
                "adx_proxy": 0.0,
            }

        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)

        ema20 = self._compute_ema(close, 20)
        ema50 = self._compute_ema(close, 50)

        tr = pd.concat(
            [
                high - low,
                (high - close.shift(1)).abs(),
                (low - close.shift(1)).abs(),
            ],
            axis=1,
        ).max(axis=1)
        atr = tr.rolling(14).mean().iloc[-1]
        last_close = float(close.iloc[-1])
        last_ema20 = float(ema20.iloc[-1])
        last_ema50 = float(ema50.iloc[-1])

        ema_spread_pct = abs(last_ema20 - last_ema50) / max(last_close, 1e-9) * 100.0
        atr_pct = (float(atr) / max(last_close, 1e-9) * 100.0) if not np.isnan(atr) else 0.0

        slope_20 = (last_ema20 - float(ema20.iloc[-6])) / max(last_close, 1e-9) * 100.0
        direction = "BULLISH" if last_ema20 > last_ema50 else "BEARISH"

        strength_score = min(100.0, round((ema_spread_pct * 22.0) + (abs(slope_20) * 18.0), 1))

        if ema_spread_pct >= 0.45 and abs(slope_20) >= 0.15:
            regime = "TRENDING"
            label_ar = "اتجاهي صاعد" if direction == "BULLISH" else "اتجاهي هابط"
        elif ema_spread_pct >= 0.18 or atr_pct >= 0.45:
            regime = "TRANSITIONAL"
            label_ar = "انتقالي / تذبذب نشط"
        else:
            regime = "RANGING"
            label_ar = "عرضي / تجميع"

        return {
            "regime": regime,
            "label_ar": label_ar,
            "trend_direction": direction,
            "strength_score": strength_score,
            "ema_spread_pct": round(ema_spread_pct, 3),
        }

    def evaluate_anti_top(
        self,
        df: pd.DataFrame,
        idx: Optional[int] = None,
        recent_signals: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        حظر الشراء عند القمم والمقاومات:
        1. تحقق TP في آخر 3 شموع.
        2. التواجد في أعلى 12% من نطاق 24 شمعة (Resistance Zone).
        3. وجود انحراف سلبي RSI Bearish Divergence.
        4. التمدد السعري المفرط (> 2.1 * ATR فوق EMA 20).
        """
        if df is None or len(df) < 25:
            return {"blocked": False, "reasons": []}

        end_idx = len(df) - 1 if idx is None else min(max(idx, 24), len(df) - 1)
        window = df.iloc[: end_idx + 1]
        reasons: List[str] = []

        if recent_signals:
            last_three = recent_signals[-3:]
            if any(sig == "SELL_TP" for sig in last_three):
                reasons.append("تحقق هدف جني الأرباح (TP) خلال آخر 3 شموع")

        last_24 = window.tail(24)
        range_high = float(last_24["high"].astype(float).max())
        range_low = float(last_24["low"].astype(float).min())
        current_close = float(window["close"].iloc[-1])
        span = range_high - range_low
        if span > 0:
            pos_in_range = (current_close - range_low) / span
            if pos_in_range >= 0.88:
                reasons.append(
                    f"السعر داخل منطقة مقاومة القمة ({pos_in_range * 100:.1f}% من نطاق 24 شمعة)"
                )

        close_s = window["close"].astype(float)
        high_s = window["high"].astype(float)
        low_s = window["low"].astype(float)
        ema20 = float(self._compute_ema(close_s, 20).iloc[-1])

        tr = pd.concat(
            [
                high_s - low_s,
                (high_s - close_s.shift(1)).abs(),
                (low_s - close_s.shift(1)).abs(),
            ],
            axis=1,
        ).max(axis=1)
        atr = float(tr.rolling(14).mean().iloc[-1])
        if not np.isnan(atr) and atr > 0:
            extension_mult = (current_close - ema20) / atr
            if extension_mult > 2.1:
                reasons.append(
                    f"تمدد سعري مفرط فوق EMA20 ({extension_mult:.2f}x ATR > 2.1x)"
                )

        has_div, div_reason = self.detect_bearish_divergence(window, lookback=24)
        if has_div:
            reasons.append(div_reason)

        return {
            "blocked": len(reasons) > 0,
            "reasons": reasons,
        }

    def evaluate_mtf_consensus(
        self,
        mtf_frames: Dict[str, pd.DataFrame],
    ) -> Dict[str, Any]:
        """حساب إجماع الفريمات المتعددة (1m, 15m, 1h, 4h)."""
        target_tfs = ["1m", "15m", "1h", "4h"]
        weights = {"1m": 0.15, "15m": 0.25, "1h": 0.30, "4h": 0.30}

        details: Dict[str, Dict[str, Any]] = {}
        weighted_bull_score = 0.0
        total_weight = 0.0
        missing_frames = []
        bullish_count = 0
        bearish_count = 0

        for tf in target_tfs:
            df = mtf_frames.get(tf)
            if df is None or len(df) < 30:
                missing_frames.append(tf)
                details[tf] = {
                    "timeframe": tf,
                    "bias": "NEUTRAL",
                    "score": 50.0,
                    "rsi": 50.0,
                    "above_ema20": False,
                    "ema_aligned": False,
                }
                continue

            close = df["close"].astype(float)
            ema20 = self._compute_ema(close, 20)
            ema50 = self._compute_ema(close, 50)
            rsi = self._compute_rsi(close, 14)

            ema12 = self._compute_ema(close, 12)
            ema26 = self._compute_ema(close, 26)
            macd_line = ema12 - ema26
            macd_signal = self._compute_ema(macd_line, 9)
            macd_hist = float((macd_line - macd_signal).iloc[-1])

            c_now = float(close.iloc[-1])
            e20_now = float(ema20.iloc[-1])
            e50_now = float(ema50.iloc[-1])
            rsi_now = float(rsi.iloc[-1])

            points = 0.0
            if c_now > e20_now:
                points += 30.0
            if e20_now > e50_now:
                points += 30.0
            if rsi_now > 52.0:
                points += 20.0
            elif rsi_now >= 48.0:
                points += 10.0
            if macd_hist > 0:
                points += 20.0

            if points >= 65.0:
                bias = "BULLISH"
                bullish_count += 1
            elif points <= 35.0:
                bias = "BEARISH"
                bearish_count += 1
            else:
                bias = "NEUTRAL"

            w = weights.get(tf, 0.25)
            weighted_bull_score += points * w
            total_weight += w

            details[tf] = {
                "timeframe": tf,
                "bias": bias,
                "score": round(points, 1),
                "rsi": round(rsi_now, 1),
                "above_ema20": bool(c_now > e20_now),
                "ema_aligned": bool(e20_now > e50_now),
            }

        consensus_pct = round(
            (weighted_bull_score / total_weight) if total_weight > 0 else 50.0,
            1,
        )

        if consensus_pct >= 72.0:
            overall_bias = "STRONG_BULLISH"
            summary_ar = "إجماع صاعد قوي عبر الفريمات"
        elif consensus_pct >= 58.0:
            overall_bias = "BULLISH"
            summary_ar = "ميل صاعد مدعوم بالفريمات الأعلى"
        elif consensus_pct <= 28.0:
            overall_bias = "STRONG_BEARISH"
            summary_ar = "إجماع هابط قوي — تجنب الشراء"
        elif consensus_pct <= 42.0:
            overall_bias = "BEARISH"
            summary_ar = "ميل هابط في الفريمات الأعلى"
        else:
            overall_bias = "MIXED"
            summary_ar = "تباين بين الفريمات (حذر)"

        if missing_frames:
            overall_bias = "MIXED"
            summary_ar = "بيانات الفريمات غير مكتملة: " + ", ".join(missing_frames)

        return {
            "complete": not missing_frames,
            "missing_frames": missing_frames,
            "mtf_consensus_pct": consensus_pct,
            "overall_bias": overall_bias,
            "summary_ar": summary_ar,
            "bullish_frames": bullish_count,
            "bearish_frames": bearish_count,
            "frames": details,
        }

    def analyze_order_book_and_delta(
        self,
        order_book: Optional[Dict[str, Any]],
        df: pd.DataFrame,
        levels: int = 20,
    ) -> Dict[str, Any]:
        """تحليل عمق دفتر الأوامر (Bid vs Ask) وصافي دلتا حجم التداول (Volume Delta)."""
        bid_usdt = 0.0
        ask_usdt = 0.0
        best_bid = 0.0
        best_ask = 0.0
        bid_wall_price = 0.0
        bid_wall_usdt = 0.0
        ask_wall_price = 0.0
        ask_wall_usdt = 0.0

        if order_book and isinstance(order_book, dict):
            bids = (order_book.get("bids") or [])[:levels]
            asks = (order_book.get("asks") or [])[:levels]

            if bids:
                best_bid = float(bids[0][0])
                for price, qty in bids:
                    notional = float(price) * float(qty)
                    bid_usdt += notional
                    if notional > bid_wall_usdt:
                        bid_wall_usdt = notional
                        bid_wall_price = float(price)

            if asks:
                best_ask = float(asks[0][0])
                for price, qty in asks:
                    notional = float(price) * float(qty)
                    ask_usdt += notional
                    if notional > ask_wall_usdt:
                        ask_wall_usdt = notional
                        ask_wall_price = float(price)

        total_book_usdt = bid_usdt + ask_usdt
        if total_book_usdt > 0:
            bid_share_pct = round((bid_usdt / total_book_usdt) * 100.0, 1)
            ask_share_pct = round((ask_usdt / total_book_usdt) * 100.0, 1)
            imbalance_pct = round(((bid_usdt - ask_usdt) / total_book_usdt) * 100.0, 1)
            bid_ask_ratio = round(bid_usdt / max(ask_usdt, 1e-6), 2)
        else:
            bid_share_pct = 50.0
            ask_share_pct = 50.0
            imbalance_pct = 0.0
            bid_ask_ratio = 1.0

        mid_price = (best_bid + best_ask) / 2.0 if (best_bid > 0 and best_ask > 0) else 0.0
        spread_pct = (
            round(((best_ask - best_bid) / mid_price) * 100.0, 4)
            if mid_price > 0
            else 0.0
        )

        net_delta_usdt = 0.0
        volume_delta_pct = 0.0
        last_candle_delta_usdt = 0.0

        if df is not None and len(df) >= 5:
            recent = df.tail(15).copy()
            highs = recent["high"].astype(float)
            lows = recent["low"].astype(float)
            closes = recent["close"].astype(float)
            vols = recent["volume"].astype(float)

            candle_range = (highs - lows).replace(0.0, np.nan)
            buy_ratio = ((closes - lows) / candle_range).fillna(0.5).clip(0.0, 1.0)
            sell_ratio = 1.0 - buy_ratio

            buy_vol_usdt = vols * closes * buy_ratio
            sell_vol_usdt = vols * closes * sell_ratio
            deltas = buy_vol_usdt - sell_vol_usdt

            net_delta_usdt = float(deltas.sum())
            total_vol_usdt = float((vols * closes).sum())
            last_candle_delta_usdt = float(deltas.iloc[-1])

            if total_vol_usdt > 0:
                volume_delta_pct = round((net_delta_usdt / total_vol_usdt) * 100.0, 1)

        if imbalance_pct >= 12.0 and volume_delta_pct >= 5.0:
            flow_bias = "STRONG_BUY_FLOW"
            flow_label_ar = "تدفق شرائي قوي وسيولة داعمة"
        elif imbalance_pct >= 5.0 or volume_delta_pct >= 6.0:
            flow_bias = "BUY_FLOW"
            flow_label_ar = "تفوق نسبي للمشترين"
        elif imbalance_pct <= -12.0 and volume_delta_pct <= -5.0:
            flow_bias = "STRONG_SELL_FLOW"
            flow_label_ar = "ضغط بيعي وعروض كثيفة"
        elif imbalance_pct <= -5.0 or volume_delta_pct <= -6.0:
            flow_bias = "SELL_FLOW"
            flow_label_ar = "تفوق نسبي للبائعين"
        else:
            flow_bias = "BALANCED"
            flow_label_ar = "توازن في السيولة وتدفق الأوامر"

        return {
            "bid_usdt": round(bid_usdt, 2),
            "ask_usdt": round(ask_usdt, 2),
            "bid_share_pct": bid_share_pct,
            "ask_share_pct": ask_share_pct,
            "bid_ask_ratio": bid_ask_ratio,
            "imbalance_pct": imbalance_pct,
            "spread_pct": spread_pct,
            "bid_wall_price": bid_wall_price,
            "bid_wall_usdt": round(bid_wall_usdt, 2),
            "ask_wall_price": ask_wall_price,
            "ask_wall_usdt": round(ask_wall_usdt, 2),
            "net_delta_usdt": round(net_delta_usdt, 2),
            "last_candle_delta_usdt": round(last_candle_delta_usdt, 2),
            "volume_delta_pct": volume_delta_pct,
            "flow_bias": flow_bias,
            "flow_label_ar": flow_label_ar,
        }