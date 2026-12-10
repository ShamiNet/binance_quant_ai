from __future__ import annotations

import asyncio
from datetime import datetime, timezone

from ai.predictor import SpotAIPredictor
from analysis.scanner import SpotMarketScanner
from config.settings import settings
from core.logger import get_logger
from data.binance_client import BinanceDataClient
from notifications.telegram_notifier import TelegramNotifier
from storage.database import SignalDatabase

logger = get_logger("monitor_24_7")

MONITORED_TIMEFRAMES = ["1h", "4h"]
TOP_LIQUID_COINS = 35
CHECK_INTERVAL_SECONDS = 300  # فحص دوري كل 5 دقائق


class HotReloadPredictorManager:
    """يدير النماذج ويعيد تحميلها تلقائياً عند تحديث ملفات .joblib."""

    def __init__(self, timeframes: list[str]) -> None:
        self.timeframes = timeframes
        self._cache: dict[str, tuple[float, SpotAIPredictor]] = {}

    def get(self, timeframe: str) -> SpotAIPredictor:
        model_path = settings.base_dir / "models" / f"spot_lgbm_{timeframe}.joblib"
        mtime = model_path.stat().st_mtime if model_path.exists() else -1.0
        cached = self._cache.get(timeframe)
        if cached is not None and cached[0] == mtime:
            return cached[1]

        predictor = SpotAIPredictor(timeframe=timeframe)
        self._cache[timeframe] = (mtime, predictor)
        return predictor


async def run_monitoring_cycle(
    db: SignalDatabase,
    notifier: TelegramNotifier,
    manager: HotReloadPredictorManager,
) -> int:
    total_new_alerts = 0
    async with BinanceDataClient(use_auth=False) as client:
        for tf in MONITORED_TIMEFRAMES:
            predictor = manager.get(tf)
            scanner = SpotMarketScanner(
                client=client,
                predictor=predictor,
                min_ai_confidence=None,  # تطبيق العتبة المثلى تلقائياً
            )
            logger.info(
                "فحص فريم %s (العتبة المثلى المطبقة: %.2f%% | أعلى %d عملة)...",
                tf,
                scanner.min_ai_confidence,
                TOP_LIQUID_COINS,
            )
            try:
                signals = await scanner.scan_market(timeframe=tf, top_n=TOP_LIQUID_COINS)
                new_count = 0
                for sig in signals:
                    if not db.is_signal_already_sent(sig):
                        if db.save_signal(sig):
                            await notifier.send_spot_signal(sig)
                            new_count += 1
                            total_new_alerts += 1

                logger.info(
                    "نتيجة فريم %s: إجمالي الإشارات=%d | إشارات جديدة مرسلة=%d",
                    tf,
                    len(signals),
                    new_count,
                )
            except Exception as exc:
                logger.exception("خطأ أثناء فحص فريم %s: %s", tf, exc)

    return total_new_alerts


async def main() -> None:
    db = SignalDatabase()
    notifier = TelegramNotifier()
    manager = HotReloadPredictorManager(MONITORED_TIMEFRAMES)

    p_1h = manager.get("1h")
    p_4h = manager.get("4h")

    startup_msg = (
        "🤖 <b>تم تشغيل المراقب الآلي المستمر 24/7 (Spot Quant & AI)</b>\n"
        f"⏱ <b>الفريمات:</b> <code>{', '.join(MONITORED_TIMEFRAMES)}</code>\n"
        f"🎯 <b>عتبة 1h المثلى:</b> <code>{p_1h.optimal_threshold_pct or 42.0}%</code>\n"
        f"🎯 <b>عتبة 4h المثلى:</b> <code>{p_4h.optimal_threshold_pct or 42.0}%</code>\n"
        f"🔄 <b>دورة الفحص:</b> كل <code>{CHECK_INTERVAL_SECONDS // 60}</code> دقائق"
    )
    await notifier.send_text(startup_msg)
    logger.info("بدأ المراقب الآلي المستمر العمل بنجاح.")

    while True:
        now_utc = datetime.now(timezone.utc)
        logger.info("=== بدء دورة الفحص (%s UTC) ===", now_utc.strftime("%Y-%m-%d %H:%M"))
        await run_monitoring_cycle(db, notifier, manager)
        await asyncio.sleep(CHECK_INTERVAL_SECONDS)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("تم إيقاف المراقب الآلي يدوياً.")