from __future__ import annotations

import html
from typing import Any

import aiohttp

from analysis.scanner import SpotSignal
from config.settings import settings
from core.logger import get_logger

logger = get_logger(__name__)


class TelegramNotifier:
    """مُرسل إشعارات غير متزامن إلى بوت تيليجرام مع دعم الأزرار التفاعلية (Inline Keyboard)."""

    def __init__(
        self,
        bot_token: str | None = None,
        chat_id: str | None = None,
    ) -> None:
        self.bot_token = (bot_token or settings.telegram_bot_token).strip()
        self.chat_id = (chat_id or settings.telegram_chat_id).strip()

    @property
    def is_configured(self) -> bool:
        return bool(self.bot_token and self.chat_id)

    async def send_text(
        self,
        message: str,
        reply_markup: dict[str, Any] | None = None,
        target_chat_id: str | None = None,
    ) -> bool:
        chat = (target_chat_id or self.chat_id).strip()
        if not self.bot_token or not chat:
            logger.warning("إعدادات تيليجرام غير مكتملة في ملف .env؛ تم تخطي الإرسال.")
            return False

        url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        payload: dict[str, Any] = {
            "chat_id": chat,
            "text": message,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        if reply_markup is not None:
            payload["reply_markup"] = reply_markup

        try:
            timeout = aiohttp.ClientTimeout(total=15)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.post(url, json=payload) as response:
                    data = await response.json()
                    if response.status == 200 and data.get("ok"):
                        logger.info("تم إرسال الإشعار إلى تيليجرام بنجاح.")
                        return True

                    logger.error(
                        "فشل إرسال رسالة تيليجرام (HTTP %d): %s",
                        response.status,
                        data,
                    )
                    return False
        except Exception as exc:
            logger.exception("خطأ أثناء الاتصال بخادم تيليجرام: %s", exc)
            return False

    async def send_spot_signal(self, signal: SpotSignal) -> bool:
        symbol_safe = html.escape(signal.symbol)
        tf_safe = html.escape(signal.timeframe)
        candle_str = signal.candle_time.strftime("%Y-%m-%d %H:%M UTC")
        reasons_lines = "\n".join(
            f"• {html.escape(reason)}" for reason in signal.reasons
        )

        ai_line = (
            f"🧠 <b>ثقة الذكاء الاصطناعي:</b> <code>{signal.ai_confidence_pct:.1f}%</code>\n"
            if signal.ai_confidence_pct is not None
            else "🧠 <b>ثقة الذكاء الاصطناعي:</b> <i>تحليل فني فقط</i>\n"
        )

        msg = (
            f"🟢 <b>فرصة شراء فوري (SPOT ONLY)</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"🪙 <b>الزوج:</b> <code>{symbol_safe}</code>\n"
            f"⏱ <b>الفريم الزمني:</b> <code>{tf_safe}</code>\n"
            f"🕒 <b>إغلاق الشمعة:</b> {candle_str}\n"
            f"{ai_line}\n"
            f"💰 <b>سعر الدخول المرجعي:</b> <code>{signal.entry_price:.6g}</code> USDT\n"
            f"🛑 <b>وقف الخسارة (SL):</b> <code>{signal.stop_loss:.6g}</code> USDT (-{signal.risk_pct:.2f}%)\n"
            f"🎯 <b>الهدف الأول (TP1):</b> <code>{signal.take_profit_1:.6g}</code> USDT (+{signal.reward_pct:.2f}%)\n"
            f"🚀 <b>الهدف الثاني (TP2):</b> <code>{signal.take_profit_2:.6g}</code> USDT\n\n"
            f"📊 <b>المؤشرات:</b> RSI = {signal.rsi_14:.1f} | السيولة = {signal.volume_ratio:.2f}x\n"
            f"📋 <b>أسباب الإشارة:</b>\n{reasons_lines}\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"⚠️ <i>تنبيه تحليلي آلي للسوق الفوري فقط — التزم بإدارة رأس المال.</i>"
        )

        base_coin = signal.symbol.replace("/USDT", "").strip()
        keyboard = {
            "inline_keyboard": [
                [
                    {
                        "text": f"🔍 فحص لحظي ({base_coin})",
                        "callback_data": f"inspect:{base_coin}:{signal.timeframe}",
                    },
                    {
                        "text": "💼 المحفظة",
                        "callback_data": "menu:portfolio",
                    },
                ],
                [
                    {
                        "text": "🟢 شراء 50$ Testnet",
                        "callback_data": f"buy_ask:{base_coin}:50",
                    },
                    {
                        "text": "🟢 شراء 100$ Testnet",
                        "callback_data": f"buy_ask:{base_coin}:100",
                    },
                ],
            ]
        }
        return await self.send_text(msg, reply_markup=keyboard)