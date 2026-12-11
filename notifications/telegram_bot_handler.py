from __future__ import annotations

import asyncio
import html
import os
from typing import Any

import aiohttp

from config.settings import settings
from core.logger import get_logger

logger = get_logger("notifications.telegram_bot")


class InteractiveTelegramBot:
    """بوت تيليجرام تفاعلي يعمل عبر Long Polling ويتصل داخلياً بخادم FastAPI."""

    def __init__(self, api_base_url: str = "http://127.0.0.1:8555") -> None:
        self.bot_token = settings.telegram_bot_token.strip()
        self.allowed_chat_id = settings.telegram_chat_id.strip()
        self.api_base_url = api_base_url.rstrip("/")
        self._offset: int = 0
        self._task: asyncio.Task[Any] | None = None
        self._running: bool = False

    @property
    def is_configured(self) -> bool:
        return bool(self.bot_token and self.allowed_chat_id)

    def ensure_started(self) -> None:
        if not self.is_configured:
            logger.warning("بوت تيليجرام التفاعلي غير مفعّل لعدم اكتمال TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID.")
            return
        if self._task is not None and not self._task.done():
            return
        self._running = True
        self._task = asyncio.create_task(self._polling_loop(), name="telegram_interactive_bot")
        logger.info("تم تشغيل بوت تيليجرام التفاعلي بنجاح (Long Polling).")

    async def stop(self) -> None:
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    async def _tg_call(
        self,
        session: aiohttp.ClientSession,
        method: str,
        payload: dict[str, Any],
        timeout_sec: int = 20,
    ) -> dict[str, Any]:
        url = f"https://api.telegram.org/bot{self.bot_token}/{method}"
        async with session.post(
            url,
            json=payload,
            timeout=aiohttp.ClientTimeout(total=timeout_sec),
        ) as resp:
            return await resp.json()

    async def _api_request(
        self,
        session: aiohttp.ClientSession,
        method: str,
        path: str,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = f"{self.api_base_url}{path}"
        timeout = aiohttp.ClientTimeout(total=45)
        headers = {"Authorization": "Bearer " + os.getenv("QUANT_API_TOKEN", "")}
        async with session.request(method, url, json=json_body, timeout=timeout,
                                   headers=headers, allow_redirects=False) as resp:
            data = await resp.json()
            if resp.status >= 400:
                detail = data.get("detail", str(data))
                raise RuntimeError(str(detail))
            return data

    def _main_menu_keyboard(self) -> dict[str, Any]:
        return {
            "inline_keyboard": [
                [
                    {"text": "💼 المحفظة والصفقات", "callback_data": "menu:portfolio"},
                    {"text": "🛡️ حارس الصفقات", "callback_data": "menu:guard"},
                ],
                [
                    {"text": "🔍 فحص BTC (1h)", "callback_data": "inspect:BTC:1h"},
                    {"text": "🔍 فحص ETH (1h)", "callback_data": "inspect:ETH:1h"},
                    {"text": "🔍 فحص SOL (1h)", "callback_data": "inspect:SOL:1h"},
                ],
                [
                    {"text": "📡 مسح السوق (1h)", "callback_data": "scan:1h"},
                    {"text": "📡 مسح السوق (15m)", "callback_data": "scan:15m"},
                ],
            ]
        }

    async def _send_message(
        self,
        session: aiohttp.ClientSession,
        chat_id: str,
        text: str,
        reply_markup: dict[str, Any] | None = None,
    ) -> None:
        payload: dict[str, Any] = {
            "chat_id": chat_id,
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        if reply_markup is not None:
            payload["reply_markup"] = reply_markup
        await self._tg_call(session, "sendMessage", payload)

    async def _handle_inspect(
        self,
        session: aiohttp.ClientSession,
        chat_id: str,
        symbol: str,
        timeframe: str = "1h",
    ) -> None:
        clean_sym = symbol.upper().strip().replace("/USDT", "")
        await self._send_message(
            session,
            chat_id,
            f"⏳ جاري تحليل <b>{html.escape(clean_sym)}/USDT</b> على فريم <code>{html.escape(timeframe)}</code>...",
        )
        try:
            report = await self._api_request(
                session,
                "POST",
                "/coin/inspect",
                {"symbol": f"{clean_sym}/USDT", "timeframe": timeframe},
            )
            verdict = html.escape(str(report.get("verdict_title", "--")))
            summary = html.escape(str(report.get("verdict_summary", "")))
            price = report.get("live_price", 0)
            sl = report.get("stop_loss", 0)
            tp1 = report.get("take_profit_1", 0)
            ai_conf = report.get("ai_confidence_pct")
            thresh = report.get("optimal_threshold_pct", 42.0)
            rsi = report.get("rsi_14", 0)
            adx = report.get("adx_14", 0)

            ai_text = (
                f"<code>{ai_conf:.1f}%</code> (العتبة: {thresh:.1f}%)"
                if ai_conf is not None
                else "<i>غير مدرّب لهذا الفريم</i>"
            )

            advisory = report.get("trade_advisory") or {}
            adv_headline = html.escape(str(advisory.get("headline", "")))

            msg = (
                f"📊 <b>تقرير الفحص الكمي: {clean_sym}/USDT ({timeframe})</b>\n"
                f"━━━━━━━━━━━━━━━━━━━━\n"
                f"📌 <b>الحكم:</b> {verdict}\n"
                f"🧭 <b>التوجيه:</b> {adv_headline}\n"
                f"💬 <i>{summary}</i>\n\n"
                f"💵 <b>السعر اللحظي:</b> <code>{price}</code> USDT\n"
                f"🧠 <b>ثقة AI:</b> {ai_text}\n"
                f"🛑 <b>وقف الخسارة (SL):</b> <code>{sl}</code>\n"
                f"🎯 <b>الهدف الأول (TP1):</b> <code>{tp1}</code>\n"
                f"📈 <b>RSI / ADX:</b> {rsi} / {adx}\n"
                f"━━━━━━━━━━━━━━━━━━━━"
            )

            kb = {
                "inline_keyboard": [
                    [
                        {
                            "text": "🟢 شراء 50$ Testnet",
                            "callback_data": f"buy_ask:{clean_sym}:50",
                        },
                        {
                            "text": "🟢 شراء 100$ Testnet",
                            "callback_data": f"buy_ask:{clean_sym}:100",
                        },
                    ],
                    [
                        {"text": "15m", "callback_data": f"inspect:{clean_sym}:15m"},
                        {"text": "1h", "callback_data": f"inspect:{clean_sym}:1h"},
                        {"text": "4h", "callback_data": f"inspect:{clean_sym}:4h"},
                        {"text": "🏠 القائمة", "callback_data": "menu:home"},
                    ],
                ]
            }
            await self._send_message(session, chat_id, msg, reply_markup=kb)
        except Exception as exc:
            await self._send_message(
                session,
                chat_id,
                f"❌ تعذر فحص <b>{html.escape(clean_sym)}</b>: {html.escape(str(exc))}",
            )

    async def _handle_portfolio(self, session: aiohttp.ClientSession, chat_id: str) -> None:
        try:
            data = await self._api_request(session, "GET", "/testnet/portfolio")
            usdt = float(data.get("usdt_available", 0.0))
            total_val = float(data.get("total_portfolio_usdt", usdt))
            holdings = data.get("holdings") or []

            lines = [
                "💼 <b>محفظة Spot Testnet الحالية</b>",
                "━━━━━━━━━━━━━━━━━━━━",
                f"💵 <b>رصيد USDT المتاح:</b> <code>{usdt:.2f}</code> USDT",
                f"🏦 <b>إجمالي قيمة المحفظة:</b> <code>{total_val:.2f}</code> USDT",
                "",
            ]

            buttons: list[list[dict[str, str]]] = []
            if not holdings:
                lines.append("📭 لا توجد عملات مفتوحة في المحفظة حالياً.")
            else:
                lines.append("<b>الأصول المفتوحة:</b>")
                for h in holdings[:8]:
                    asset = str(h.get("asset", ""))
                    qty = float(h.get("free", 0.0))
                    val_usdt = float(h.get("usdt_value", 0.0))
                    if val_usdt < 5.0:
                        continue
                    lines.append(
                        f"• <b>{html.escape(asset)}</b>: <code>{qty:.6g}</code> (≈ <code>{val_usdt:.2f}$</code>)"
                    )
                    buttons.append(
                        [
                            {
                                "text": f"🔍 فحص {asset}",
                                "callback_data": f"inspect:{asset}:1h",
                            },
                            {
                                "text": f"🔴 بيع 100% ({asset})",
                                "callback_data": f"sell_ask:{asset}:{qty}",
                            },
                        ]
                    )

            buttons.append(
                [
                    {"text": "🔄 تحديث المحفظة", "callback_data": "menu:portfolio"},
                    {"text": "🏠 القائمة الرئيسية", "callback_data": "menu:home"},
                ]
            )
            await self._send_message(
                session,
                chat_id,
                "\n".join(lines),
                reply_markup={"inline_keyboard": buttons},
            )
        except Exception as exc:
            await self._send_message(
                session,
                chat_id,
                f"❌ تعذر جلب بيانات المحفظة: {html.escape(str(exc))}",
            )

    async def _handle_guard_status(self, session: aiohttp.ClientSession, chat_id: str) -> None:
        try:
            st = await self._api_request(session, "GET", "/risk/guard/status")
            enabled = bool(st.get("guard_enabled", True))
            positions = st.get("positions") or []

            status_badge = "🟢 نشط ويعمل" if enabled else "🔴 متوقف مؤقتاً"
            lines = [
                "🛡️ <b>حارس الصفقات التلقائي (Position Guard)</b>",
                "━━━━━━━━━━━━━━━━━━━━",
                f"⚙️ <b>الحالة:</b> {status_badge}",
                f"📌 <b>عدد الصفقات المراقبة:</b> <code>{len(positions)}</code>",
                "",
            ]

            for pos in positions:
                sym = html.escape(str(pos.get("symbol", "")))
                entry = pos.get("entry_price", 0)
                sl = pos.get("stop_loss", 0)
                tp1 = pos.get("take_profit_1", 0)
                be_done = "✅" if pos.get("break_even_activated") else "⏳"
                lines.append(
                    f"• <b>{sym}</b> | دخول: <code>{entry}</code> | SL: <code>{sl}</code> | TP1: <code>{tp1}</code> | BE: {be_done}"
                )

            toggle_target = "0" if enabled else "1"
            toggle_text = "⏸️ إيقاف الحارس مؤقتاً" if enabled else "▶️ تفعيل الحارس الآن"

            kb = {
                "inline_keyboard": [
                    [{"text": toggle_text, "callback_data": f"guard_toggle:{toggle_target}"}],
                    [
                        {"text": "🔄 تحديث", "callback_data": "menu:guard"},
                        {"text": "🏠 القائمة", "callback_data": "menu:home"},
                    ],
                ]
            }
            await self._send_message(session, chat_id, "\n".join(lines), reply_markup=kb)
        except Exception as exc:
            await self._send_message(
                session,
                chat_id,
                f"❌ تعذر جلب حالة الحارس: {html.escape(str(exc))}",
            )

    async def _handle_scan(
        self,
        session: aiohttp.ClientSession,
        chat_id: str,
        timeframe: str = "1h",
    ) -> None:
        await self._send_message(
            session,
            chat_id,
            f"📡 جاري مسح أعلى 25 عملة سيولة على فريم <code>{html.escape(timeframe)}</code>...",
        )
        try:
            res = await self._api_request(
                session,
                "POST",
                "/scanner/run",
                {
                    "timeframe": timeframe,
                    "top_n": 25,
                    "notify_telegram": False,
                },
            )
            found = int(res.get("signals_found", 0))
            signals = res.get("signals") or []
            if found == 0:
                await self._send_message(
                    session,
                    chat_id,
                    f"ℹ️ اكتمل المسح على فريم <code>{timeframe}</code>: لا توجد فرص مطابقة للشروط حالياً.",
                    reply_markup=self._main_menu_keyboard(),
                )
                return

            lines = [
                f"✅ <b>نتائج المسح الفوري ({timeframe}) — {found} فرصة:</b>",
                "━━━━━━━━━━━━━━━━━━━━",
            ]
            buttons: list[list[dict[str, str]]] = []
            for s in signals[:6]:
                sym = str(s.get("symbol", ""))
                base = sym.replace("/USDT", "")
                price = s.get("entry_price", 0)
                ai_p = s.get("ai_confidence_pct")
                ai_str = f" | AI: {ai_p:.1f}%" if ai_p is not None else ""
                lines.append(f"• <b>{html.escape(sym)}</b> @ <code>{price}</code>{ai_str}")
                buttons.append(
                    [
                        {
                            "text": f"🔍 تقرير {base}",
                            "callback_data": f"inspect:{base}:{timeframe}",
                        },
                        {
                            "text": f"🟢 شراء 50$ ({base})",
                            "callback_data": f"buy_ask:{base}:50",
                        },
                    ]
                )
            buttons.append([{"text": "🏠 القائمة الرئيسية", "callback_data": "menu:home"}])
            await self._send_message(
                session,
                chat_id,
                "\n".join(lines),
                reply_markup={"inline_keyboard": buttons},
            )
        except Exception as exc:
            await self._send_message(
                session,
                chat_id,
                f"❌ فشل مسح السوق: {html.escape(str(exc))}",
            )

    async def _process_text_command(
        self,
        session: aiohttp.ClientSession,
        chat_id: str,
        text: str,
    ) -> None:
        raw = text.strip()
        parts = raw.split()
        cmd = parts[0].lower().split("@")[0]

        if cmd in {"/start", "/menu", "/help"}:
            welcome = (
                "🤖 <b>لوحة تحكم Binance Quant AI (Spot Only)</b>\n"
                "━━━━━━━━━━━━━━━━━━━━\n"
                "اختر من الأزرار بالأسفل أو أرسل الأوامر مباشرة:\n"
                "• <code>/inspect SOL</code> أو <code>/inspect ETH 15m</code> — فحص عملة\n"
                "• <code>/portfolio</code> — المحفظة والصفقات المفتوحة\n"
                "• <code>/guard</code> — حالة حارس الصفقات الآلي\n"
                "• <code>/scan 1h</code> — تشغيل مسح فوري للسوق"
            )
            await self._send_message(
                session,
                chat_id,
                welcome,
                reply_markup=self._main_menu_keyboard(),
            )
        elif cmd == "/inspect":
            if len(parts) < 2:
                await self._send_message(
                    session,
                    chat_id,
                    "⚠️ اكتب رمز العملة بعد الأمر، مثال:\n<code>/inspect SOL</code> أو <code>/inspect BTC 15m</code>",
                )
                return
            sym = parts[1]
            tf = parts[2] if len(parts) >= 3 else "1h"
            await self._handle_inspect(session, chat_id, sym, tf)
        elif cmd == "/portfolio":
            await self._handle_portfolio(session, chat_id)
        elif cmd == "/guard":
            await self._handle_guard_status(session, chat_id)
        elif cmd == "/scan":
            tf = parts[1] if len(parts) >= 2 else "1h"
            await self._handle_scan(session, chat_id, tf)
        else:
            # إذا كتب المستخدم رمز عملة مباشرة بدون شرطة مائلة مثل: SOL أو ETH
            if len(parts) == 1 and parts[0].isalpha() and 2 <= len(parts[0]) <= 10:
                await self._handle_inspect(session, chat_id, parts[0], "1h")
            else:
                await self._send_message(
                    session,
                    chat_id,
                    "ℹ️ أمر غير معروف. أرسل /menu لعرض لوحة التحكم.",
                )

    async def _process_callback(
        self,
        session: aiohttp.ClientSession,
        callback_query: dict[str, Any],
    ) -> None:
        cb_id = callback_query.get("id", "")
        data = str(callback_query.get("data", ""))
        msg = callback_query.get("message") or {}
        chat_id = str((msg.get("chat") or {}).get("id", ""))

        if chat_id != self.allowed_chat_id:
            return

        await self._tg_call(session, "answerCallbackQuery", {"callback_query_id": cb_id})

        parts = data.split(":")
        action = parts[0]

        if action == "menu":
            sub = parts[1] if len(parts) > 1 else "home"
            if sub == "portfolio":
                await self._handle_portfolio(session, chat_id)
            elif sub == "guard":
                await self._handle_guard_status(session, chat_id)
            else:
                await self._send_message(
                    session,
                    chat_id,
                    "🤖 <b>القائمة الرئيسية — اختر الإجراء المطلوب:</b>",
                    reply_markup=self._main_menu_keyboard(),
                )
        elif action == "inspect" and len(parts) >= 3:
            await self._handle_inspect(session, chat_id, parts[1], parts[2])
        elif action == "scan" and len(parts) >= 2:
            await self._handle_scan(session, chat_id, parts[1])
        elif action == "guard_toggle" and len(parts) >= 2:
            enabled = parts[1] == "1"
            await self._api_request(
                session,
                "POST",
                "/risk/guard/toggle",
                {"enabled": enabled},
            )
            await self._handle_guard_status(session, chat_id)
        elif action == "buy_ask" and len(parts) >= 3:
            coin = parts[1]
            amount = parts[2]
            kb = {
                "inline_keyboard": [
                    [
                        {
                            "text": f"✅ تأكيد شراء {coin} بمبلغ {amount}$ الآن",
                            "callback_data": f"buy_exec:{coin}:{amount}",
                        },
                        {"text": "❌ إلغاء", "callback_data": "menu:home"},
                    ]
                ]
            }
            await self._send_message(
                session,
                chat_id,
                f"⚠️ <b>تأكيد أمر شراء فوري (Spot Testnet):</b>\nهل تريد تنفيذ شراء <b>{html.escape(coin)}/USDT</b> بقيمة <code>{html.escape(amount)} USDT</code>؟",
                reply_markup=kb,
            )
        elif action == "buy_exec" and len(parts) >= 3:
            coin = parts[1]
            amount = float(parts[2])
            try:
                res = await self._api_request(
                    session,
                    "POST",
                    "/testnet/execute-buy",
                    {
                        "symbol": f"{coin}/USDT",
                        "usdt_amount": amount,
                        "confirmed": True,
                    },
                )
                qty = res.get("filled_qty", 0)
                avg_p = res.get("avg_price", 0)
                await self._send_message(
                    session,
                    chat_id,
                    f"✅ <b>تم تنفيذ الشراء بنجاح على Testnet!</b>\n"
                    f"🪙 الزوج: <code>{coin}/USDT</code>\n"
                    f"📦 الكمية: <code>{qty}</code>\n"
                    f"💵 متوسط السعر: <code>{avg_p}</code> USDT",
                    reply_markup=self._main_menu_keyboard(),
                )
            except Exception as exc:
                await self._send_message(
                    session,
                    chat_id,
                    f"❌ فشل تنفيذ الشراء: {html.escape(str(exc))}",
                )
        elif action == "sell_ask" and len(parts) >= 3:
            coin = parts[1]
            qty = parts[2]
            kb = {
                "inline_keyboard": [
                    [
                        {
                            "text": f"✅ تأكيد بيع كامل {coin} الآن",
                            "callback_data": f"sell_exec:{coin}:{qty}",
                        },
                        {"text": "❌ إلغاء", "callback_data": "menu:portfolio"},
                    ]
                ]
            }
            await self._send_message(
                session,
                chat_id,
                f"⚠️ <b>تأكيد أمر بيع فوري (Spot Testnet):</b>\nهل تريد بيع <code>{html.escape(qty)}</code> من <b>{html.escape(coin)}/USDT</b> بسعر السوق؟",
                reply_markup=kb,
            )
        elif action == "sell_exec" and len(parts) >= 3:
            coin = parts[1]
            qty = float(parts[2])
            try:
                res = await self._api_request(
                    session,
                    "POST",
                    "/testnet/execute-sell",
                    {
                        "symbol": f"{coin}/USDT",
                        "quantity": qty,
                        "confirmed": True,
                    },
                )
                received = res.get("received_usdt", 0)
                pnl = res.get("realized_pnl_usdt")
                pnl_line = f"\n📈 صافي الربح/الخسارة: <code>{pnl:+.2f} USDT</code>" if pnl is not None else ""
                await self._send_message(
                    session,
                    chat_id,
                    f"✅ <b>تم تنفيذ البيع بنجاح!</b>\n"
                    f"🪙 الزوج: <code>{coin}/USDT</code>\n"
                    f"💰 المستلم: <code>{received:.2f} USDT</code>{pnl_line}",
                    reply_markup=self._main_menu_keyboard(),
                )
            except Exception as exc:
                await self._send_message(
                    session,
                    chat_id,
                    f"❌ فشل تنفيذ البيع: {html.escape(str(exc))}",
                )

    async def _polling_loop(self) -> None:
        await asyncio.sleep(2.0)
        url = f"https://api.telegram.org/bot{self.bot_token}/getUpdates"
        async with aiohttp.ClientSession() as session:
            while self._running:
                try:
                    params = {
                        "offset": self._offset,
                        "timeout": 25,
                        "allowed_updates": ["message", "callback_query"],
                    }
                    async with session.get(
                        url,
                        params=params,
                        timeout=aiohttp.ClientTimeout(total=35),
                    ) as resp:
                        data = await resp.json()
                        if not data.get("ok"):
                            await asyncio.sleep(5)
                            continue

                        for upd in data.get("result", []):
                            self._offset = int(upd["update_id"]) + 1
                            if "callback_query" in upd:
                                await self._process_callback(session, upd["callback_query"])
                            elif "message" in upd:
                                msg = upd["message"]
                                chat_id = str((msg.get("chat") or {}).get("id", ""))
                                text = msg.get("text", "")
                                if chat_id == self.allowed_chat_id and text:
                                    await self._process_text_command(session, chat_id, text)
                except asyncio.CancelledError:
                    break
                except Exception as exc:
                    logger.warning("إعادة محاولة اتصال بوت تيليجرام بعد خطأ مؤقت: %s", exc)
                    await asyncio.sleep(5)