from __future__ import annotations

import argparse
import asyncio
import sys

from ai.predictor import SpotAIPredictor
from analysis.scanner import SpotMarketScanner
from core.logger import get_logger
from data.binance_client import BinanceDataClient
from notifications.telegram_notifier import TelegramNotifier

logger = get_logger("run_scanner")


async def execute_scanner(
    timeframe: str,
    top_n: int,
    min_ai_confidence: float,
    send_test_msg: bool = False,
) -> None:
    notifier = TelegramNotifier()
    predictor = SpotAIPredictor(timeframe=timeframe)

    if send_test_msg:
        logger.info("جاري إرسال رسالة اختبار إلى تيليجرام...")
        ok = await notifier.send_text(
            "✅ <b>تم تحديث نظام التحليل الكمي (Binance Spot + AI)!</b>\n"
            "ستصلك هنا تنبيهات فرص الشراء الفوري مرفقة بنسبة تقييم الذكاء الاصطناعي."
        )
        if not ok:
            logger.error("فشل اختبار تيليجرام. تأكد من الإعدادات في .env")
            return

    logger.info(
        "=== بدء مسح السوق الفوري (Spot + AI) | الفريم: %s | العملات: %d | حد الثقة: %.1f%% ===",
        timeframe,
        top_n,
        min_ai_confidence,
    )

    async with BinanceDataClient(use_auth=False) as client:
        scanner = SpotMarketScanner(
            client=client,
            predictor=predictor,
            min_ai_confidence=min_ai_confidence,
        )
        signals = await scanner.scan_market(timeframe=timeframe, top_n=top_n)

        if not signals:
            logger.info(
                "لا توجد عملات تطابق الشروط الفنية وتقييم الذكاء الاصطناعي حالياً على فريم %s.",
                timeframe,
            )
            return

        logger.info("تم العثور على %d فرصة شراء فوري، جاري إرسالها إلى تيليجرام...", len(signals))
        for signal in signals:
            await notifier.send_spot_signal(signal)
            await asyncio.sleep(0.5)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ماسح فرص الشراء الفوري على بايننس بالذكاء الاصطناعي وتنبيهات تيليجرام"
    )
    parser.add_argument(
        "--tf",
        type=str,
        default="1h",
        help="الفريم الزمني الاختياري (مثال: 15m, 1h, 4h, 1d)",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=35,
        help="عدد أعلى العملات سيولة للفحص",
    )
    parser.add_argument(
        "--min-ai",
        type=float,
        default=45.0,
        help="الحد الأدنى لنسبة ثقة الذكاء الاصطناعي (من 0 إلى 100)",
    )
    parser.add_argument(
        "--test-tg",
        action="store_true",
        help="إرسال رسالة تجريبية إلى تيليجرام للتأكد من الربط",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        asyncio.run(
            execute_scanner(
                timeframe=args.tf,
                top_n=args.top,
                min_ai_confidence=args.min_ai,
                send_test_msg=args.test_tg,
            )
        )
    except KeyboardInterrupt:
        logger.info("تم إيقاف التشغيل يدوياً.")
    except Exception as exc:
        logger.exception("حدث خطأ أثناء التشغيل: %s", exc)
        sys.exit(1)