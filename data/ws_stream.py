from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timezone

import websockets
from websockets.exceptions import ConnectionClosed, WebSocketException

from config.settings import settings
from core.logger import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class LiveCandle:
    symbol: str
    timeframe: str
    open_time: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    is_closed: bool


CandleCallback = Callable[[LiveCandle], Awaitable[None]]


class BinanceWebSocketStream:
    """مستقبل بث لحظي لشموع بايننس يدعم عدة عملات مع إعادة اتصال تلقائية."""

    def __init__(
        self,
        symbols: list[str],
        timeframe: str,
        on_candle: CandleCallback,
    ) -> None:
        if not symbols:
            raise ValueError("يجب تمرير عملة واحدة على الأقل لبدء البث اللحظي.")

        self.symbols = symbols
        self.timeframe = timeframe
        self.on_candle = on_candle
        self._stop_event = asyncio.Event()

    def _build_stream_url(self) -> str:
        streams = [
            f"{symbol.replace('/', '').lower()}@kline_{self.timeframe}"
            for symbol in self.symbols
        ]
        stream_path = "/".join(streams)
        return f"{settings.binance_ws_base_url}/stream?streams={stream_path}"

    def stop(self) -> None:
        logger.info("تم طلب إيقاف البث اللحظي...")
        self._stop_event.set()

    async def start(self) -> None:
        url = self._build_stream_url()
        reconnect_delay = 2.0

        while not self._stop_event.is_set():
            try:
                logger.info(
                    "جاري الاتصال ببث بايننس اللحظي لعدد %d عملات (فريم %s)...",
                    len(self.symbols),
                    self.timeframe,
                )
                async with websockets.connect(
                    url,
                    ping_interval=20,
                    ping_timeout=20,
                    close_timeout=5,
                ) as ws:
                    logger.info("تم الاتصال ببث بايننس اللحظي بنجاح.")
                    reconnect_delay = 2.0

                    while not self._stop_event.is_set():
                        try:
                            raw_msg = await asyncio.wait_for(ws.recv(), timeout=15.0)
                        except asyncio.TimeoutError:
                            continue

                        candle = self._parse_kline_message(raw_msg)
                        if candle is not None:
                            await self.on_candle(candle)

            except (ConnectionClosed, WebSocketException, OSError) as exc:
                if self._stop_event.is_set():
                    break
                logger.warning(
                    "انقطع اتصال البث اللحظي (%s). إعادة المحاولة خلال %.1f ثانية...",
                    exc,
                    reconnect_delay,
                )
                await asyncio.sleep(reconnect_delay)
                reconnect_delay = min(reconnect_delay * 2, 60.0)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.exception("خطأ غير متوقع داخل البث اللحظي: %s", exc)
                await asyncio.sleep(reconnect_delay)

        logger.info("تم إيقاف البث اللحظي بنجاح.")

    @staticmethod
    def _parse_kline_message(raw_msg: str | bytes) -> LiveCandle | None:
        try:
            payload = json.loads(raw_msg)
            data = payload.get("data", payload)
            if data.get("e") != "kline":
                return None

            kline = data["k"]
            return LiveCandle(
                symbol=str(data["s"]),
                timeframe=str(kline["i"]),
                open_time=datetime.fromtimestamp(
                    int(kline["t"]) / 1000.0, tz=timezone.utc
                ),
                open=float(kline["o"]),
                high=float(kline["h"]),
                low=float(kline["l"]),
                close=float(kline["c"]),
                volume=float(kline["v"]),
                is_closed=bool(kline["x"]),
            )
        except (KeyError, ValueError, TypeError) as exc:
            logger.error("فشل تحليل رسالة الشمعة اللحظية: %s", exc)
            return None