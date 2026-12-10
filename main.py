from __future__ import annotations

import asyncio
import sys

from config.settings import settings
from core.logger import get_logger
from data.binance_client import BinanceDataClient
from data.ws_stream import BinanceWebSocketStream, LiveCandle

logger = get_logger("main")


async def handle_live_candle(candle: LiveCandle) -> None:
    status = "مغلقة [CLOSED]" if candle.is_closed else "جارية [LIVE]"
    logger.info(
        "[WS] %-10s | %s | السعر: %-12.4f | الحجم: %-12.2f | %s",
        candle.symbol,
        candle.timeframe,
        candle.close,
        candle.volume,
        status,
    )


async def run_phase1_verification() -> None:
    logger.info("=== بدء الاختبار المتكامل للمرحلة 1 ===")

    async with BinanceDataClient(use_auth=False) as client:
        top_coins = await client.get_top_liquid_symbols(limit=5)
        if not top_coins:
            logger.error("لم يتم العثور على عملات مطابقة لشرط السيولة.")
            return

        logger.info("--- أعلى 5 عملات سيولة على بايننس (USDT) ---")
        for idx, coin in enumerate(top_coins, start=1):
            vol_formatted = f"${coin['quote_volume_24h']:,.0f}"
            logger.info(
                "%d. %-10s | السعر: %-12.4f | السيولة 24س: %16s | التغير: %+.2f%%",
                idx,
                coin["symbol"],
                coin["last_price"],
                vol_formatted,
                coin["change_24h_pct"],
            )

        primary_symbol = top_coins[0]["symbol"]
        df = await client.fetch_historical_ohlcv(
            symbol=primary_symbol,
            timeframe=settings.default_timeframe,
            limit=50,
        )
        logger.info(
            "--- آخر 3 شموع لـ %s (فريم %s) ---",
            primary_symbol,
            settings.default_timeframe,
        )
        print("\n" + df.tail(3).to_string() + "\n")

        ws_symbols = [coin["symbol"] for coin in top_coins[:3]]
        stream = BinanceWebSocketStream(
            symbols=ws_symbols,
            timeframe="1m",
            on_candle=handle_live_candle,
        )

        logger.info("سيتم تشغيل البث اللحظي لمدة 12 ثانية للتحقق من الاستقرار...")
        stream_task = asyncio.create_task(stream.start())
        await asyncio.sleep(12)
        stream.stop()
        await stream_task

    logger.info("=== اكتملت المرحلة 1 بنجاح تام ===")


def main() -> None:
    try:
        asyncio.run(run_phase1_verification())
    except KeyboardInterrupt:
        logger.info("تم إيقاف التشغيل يدوياً بواسطة المستخدم.")
    except Exception as exc:
        logger.exception("توقف الاختبار بسبب خطأ: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()