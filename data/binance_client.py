from __future__ import annotations

import asyncio
from typing import Any

import ccxt.async_support as ccxt
import pandas as pd

from config.settings import settings
from core.logger import get_logger

logger = get_logger(__name__)

# استبعاد العملات المستقرة ومنتجات العوائد
EXCLUDED_BASES: set[str] = {
    "USDC",
    "FDUSD",
    "TUSD",
    "USDP",
    "DAI",
    "BUSD",
    "EUR",
    "GBP",
    "TRY",
    "BRL",
    "AUD",
    "USD1",
    "USDE",
    "XUSD",
    "AEUR",
    "EURI",
    "RLUSD",
    "RWUSD",
    "BFUSD",
}

EXCLUDED_SUFFIXES: tuple[str, ...] = ("UP", "DOWN", "BULL", "BEAR")


def is_valid_spot_crypto(base: str) -> bool:
    """التحقق من أن الرمز عملة رقمية حقيقية وليس عملة مستقرة أو توكن أسهم."""
    b = base.upper().strip()
    if not b or b in EXCLUDED_BASES:
        return False
    if b.endswith(EXCLUDED_SUFFIXES):
        return False
    # استبعاد توكنات الأسهم في بايننس (تنتهي بحرف B وطولها 5 أحرف فأكثر مثل MSTRB, NVDAB)
    if len(b) >= 5 and b.endswith("B"):
        return False
    return True


class BinanceDataClient:
    """عميل غير متزامن لجلب البيانات التاريخية والسيولة من بايننس."""

    def __init__(self, use_auth: bool = False) -> None:
        config: dict[str, Any] = {
            "enableRateLimit": True,
            "timeout": 20000,
            "options": {
                "defaultType": "spot",
                "adjustForTimeDifference": True,
            },
        }

        if use_auth and settings.binance_api_key and settings.binance_api_secret:
            config["apiKey"] = settings.binance_api_key
            config["secret"] = settings.binance_api_secret

        self.exchange = ccxt.binance(config)

        if use_auth and settings.binance_testnet:
            self.exchange.set_sandbox_mode(True)
            logger.info("تم تفعيل وضع بيئة التجربة (Binance Testnet).")

    async def __aenter__(self) -> BinanceDataClient:
        await self.exchange.load_markets()
        logger.info("تم تحميل أسواق بايننس بنجاح (%d سوق).", len(self.exchange.markets))
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        await self.close()

    async def close(self) -> None:
        try:
            await self.exchange.close()
            logger.info("تم إغلاق اتصال عميل بايننس بشكل آمن.")
        except Exception as exc:
            logger.error("خطأ أثناء إغلاق اتصال بايننس: %s", exc)

    async def get_top_liquid_symbols(
        self,
        limit: int | None = None,
        min_quote_volume: float | None = None,
    ) -> list[dict[str, Any]]:
        """استخراج أعلى أزواج USDT سيولة في السوق الفوري خلال آخر 24 ساعة."""
        target_limit = limit or settings.top_symbols_limit
        min_vol = (
            min_quote_volume
            if min_quote_volume is not None
            else settings.min_quote_volume_usdt
        )

        tickers = await self._execute_with_retry(self.exchange.fetch_tickers)
        candidates: list[dict[str, Any]] = []

        for symbol, ticker in tickers.items():
            market = self.exchange.markets.get(symbol)
            if not market:
                continue

            if not market.get("spot") or not market.get("active"):
                continue

            if market.get("quote") != "USDT":
                continue

            base = str(market.get("base", "")).upper()
            if not is_valid_spot_crypto(base):
                continue

            quote_volume = float(ticker.get("quoteVolume") or 0.0)
            last_price = float(ticker.get("last") or 0.0)
            pct_change = float(ticker.get("percentage") or 0.0)

            if quote_volume >= min_vol and last_price > 0:
                candidates.append(
                    {
                        "symbol": symbol,
                        "last_price": last_price,
                        "quote_volume_24h": quote_volume,
                        "change_24h_pct": pct_change,
                    }
                )

        candidates.sort(key=lambda item: item["quote_volume_24h"], reverse=True)
        selected = candidates[:target_limit]
        logger.info(
            "تم اختيار %d عملة رقمية عالية السيولة (الحد الأدنى: %.0f USDT).",
            len(selected),
            min_vol,
        )
        return selected

    async def fetch_historical_ohlcv(
        self,
        symbol: str,
        timeframe: str | None = None,
        limit: int = 200,
    ) -> pd.DataFrame:
        tf = timeframe or settings.default_timeframe
        raw_ohlcv = await self._execute_with_retry(
            self.exchange.fetch_ohlcv,
            symbol,
            timeframe=tf,
            limit=min(limit, 1000),
        )

        if not raw_ohlcv:
            raise ValueError(f"لم تُرجع بايننس أي شموع للزوج {symbol} على فريم {tf}.")

        return self._ohlcv_to_dataframe(raw_ohlcv)

    async def fetch_extended_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        total_candles: int = 3000,
    ) -> pd.DataFrame:
        all_rows: list[list[Any]] = []
        end_time_ms: int | None = None
        remaining = total_candles

        while remaining > 0:
            batch_limit = min(remaining, 1000)
            params: dict[str, Any] = {}
            if end_time_ms is not None:
                params["endTime"] = end_time_ms - 1

            batch = await self._execute_with_retry(
                self.exchange.fetch_ohlcv,
                symbol,
                timeframe=timeframe,
                limit=batch_limit,
                params=params,
            )

            if not batch:
                break

            all_rows = batch + all_rows
            end_time_ms = int(batch[0][0])
            remaining -= len(batch)

            if len(batch) < batch_limit:
                break

            await asyncio.sleep(0.15)

        if not all_rows:
            raise ValueError(f"فشل جلب البيانات الممتدة للزوج {symbol}.")

        return self._ohlcv_to_dataframe(all_rows)

    @staticmethod
    def _ohlcv_to_dataframe(raw_ohlcv: list[list[Any]]) -> pd.DataFrame:
        df = pd.DataFrame(
            raw_ohlcv,
            columns=["timestamp", "open", "high", "low", "close", "volume"],
        )
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)

        numeric_cols = ["open", "high", "low", "close", "volume"]
        df[numeric_cols] = df[numeric_cols].astype("float64")

        return (
            df.drop_duplicates(subset=["timestamp"])
            .sort_values("timestamp")
            .set_index("timestamp")
        )

    async def _execute_with_retry(
        self,
        func: Any,
        *args: Any,
        max_retries: int = 3,
        **kwargs: Any,
    ) -> Any:
        delay = 1.5
        for attempt in range(1, max_retries + 1):
            try:
                return await func(*args, **kwargs)
            except ccxt.RateLimitExceeded as exc:
                logger.warning(
                    "تم الوصول لحد الطلبات (المحاولة %d/%d): %s. انتظار %.1f ثانية...",
                    attempt,
                    max_retries,
                    exc,
                    delay * 2,
                )
                await asyncio.sleep(delay * 2)
            except (ccxt.NetworkError, ccxt.RequestTimeout) as exc:
                logger.warning(
                    "خطأ في الشبكة (المحاولة %d/%d): %s. انتظار %.1f ثانية...",
                    attempt,
                    max_retries,
                    exc,
                    delay,
                )
                await asyncio.sleep(delay)
            except ccxt.ExchangeError as exc:
                logger.error("خطأ من منصة بايننس: %s", exc)
                raise

            delay *= 2

        raise RuntimeError("فشل تنفيذ الطلب بعد استنفاد جميع محاولات إعادة الاتصال.")