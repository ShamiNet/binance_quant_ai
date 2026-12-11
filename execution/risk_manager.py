import asyncio
from datetime import datetime
import inspect
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import ccxt.async_support as ccxt_async

from core.logger import get_logger
from execution.testnet_executor import SpotTestnetExecutor

logger = get_logger("risk_manager")


class AdvancedRiskManager:
    """
    وحدة إدارة المخاطر المتقدمة ومراقب الصفقات التلقائي في الخلفية:
    - حساب حجم المركز وفق قاعدة المخاطرة النسبية من رأس المال (Position Sizing)
    - تأمين نقطة الدخول (Break-Even) والوقف المتحرك (Trailing Stop Loss)
    - تنفيذ البيع الفوري تلقائياً عند تحقق الهدف أو وقف الخسارة
    """

    def __init__(
        self,
        storage_path: str = "storage/guarded_positions.json",
        check_interval_sec: float = 4.0,
    ) -> None:
        self.storage_file = Path(storage_path)
        self.storage_file.parent.mkdir(parents=True, exist_ok=True)
        self.check_interval_sec = check_interval_sec
        self.guard_enabled: bool = True
        self.positions: Dict[str, Dict[str, Any]] = {}
        self.execution_logs: List[Dict[str, Any]] = []
        self._task: Optional[asyncio.Task] = None
        self._load_state()

    def _load_state(self) -> None:
        if not self.storage_file.exists():
            return
        try:
            data = json.loads(self.storage_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self.guard_enabled = bool(data.get("guard_enabled", True))
                raw_pos = data.get("positions", {})
                if isinstance(raw_pos, dict):
                    self.positions = raw_pos
                raw_logs = data.get("execution_logs", [])
                if isinstance(raw_logs, list):
                    self.execution_logs = raw_logs[-30:]
        except Exception as exc:
            logger.warning(f"تعذر قراءة ملف الصفقات المراقبة: {exc}")

    def _save_state(self) -> None:
        try:
            payload = {
                "guard_enabled": self.guard_enabled,
                "positions": self.positions,
                "execution_logs": self.execution_logs[-30:],
            }
            self.storage_file.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as exc:
            logger.warning(f"تعذر حفظ ملف الصفقات المراقبة: {exc}")

    @staticmethod
    def _normalize_symbol(symbol: str) -> str:
        s = symbol.upper().strip()
        return s if "/" in s else f"{s}/USDT"

    def calculate_position_size(
        self,
        symbol: str,
        entry_price: float,
        stop_loss: float,
        account_balance_usdt: float,
        risk_pct: float = 1.5,
        max_allocation_pct: float = 25.0,
    ) -> Dict[str, Any]:
        """
        حساب حجم الصفقة المثالي (Spot Only):
        - risk_usdt = الرصيد المتاح * (نسبة المخاطرة / 100)
        - recommended_usdt = risk_usdt / نسبة مسافة وقف الخسارة
        """
        sym = self._normalize_symbol(symbol)
        balance = max(float(account_balance_usdt), 0.0)
        entry = float(entry_price)
        sl = float(stop_loss)
        clamped_risk = min(max(float(risk_pct), 0.25), 10.0)

        if entry <= 0:
            raise ValueError("سعر الدخول يجب أن يكون أكبر من الصفر")

        if sl <= 0 or sl >= entry:
            sl = round(entry * 0.985, 8)

        stop_distance = entry - sl
        stop_distance_pct = (stop_distance / entry) * 100.0
        risk_usdt = balance * (clamped_risk / 100.0)

        raw_position_usdt = (
            risk_usdt / (stop_distance / entry)
            if stop_distance > 0
            else balance * 0.05
        )
        max_allowed_usdt = balance * (max_allocation_pct / 100.0)
        recommended_usdt = min(raw_position_usdt, max_allowed_usdt)

        # الحد الأدنى لباينانس Spot عادة ~10-12 USDT
        if balance >= 12.0 and recommended_usdt < 12.0:
            recommended_usdt = min(12.0, balance)

        recommended_usdt = round(max(recommended_usdt, 0.0), 2)
        recommended_qty = round(recommended_usdt / entry, 6) if entry > 0 else 0.0
        actual_risk_usdt = round(recommended_qty * stop_distance, 2)

        return {
            "symbol": sym,
            "account_balance_usdt": round(balance, 2),
            "risk_pct": round(clamped_risk, 2),
            "risk_budget_usdt": round(risk_usdt, 2),
            "actual_risk_usdt": actual_risk_usdt,
            "entry_price": round(entry, 8),
            "stop_loss": round(sl, 8),
            "stop_distance_pct": round(stop_distance_pct, 2),
            "recommended_usdt": recommended_usdt,
            "recommended_quantity": recommended_qty,
            "max_allocation_pct": max_allocation_pct,
        }

    def register_position(
        self,
        symbol: str,
        quantity: float,
        entry_price: float,
        stop_loss: float,
        take_profit_1: float,
        take_profit_2: Optional[float] = None,
        break_even_enabled: bool = True,
        trailing_stop_enabled: bool = True,
        trailing_stop_pct: float = 1.2,
        timeframe: str | None = None,
        strategy_revision: int = 0,
    ) -> Dict[str, Any]:
        """تسجيل صفقة فورية في مراقب الحماية الآلي في الخلفية."""
        sym = self._normalize_symbol(symbol)
        if self.positions.get(sym, {}).get("status") == "ACTIVE":
            raise ValueError("An active guarded position already exists; protection was preserved.")
        qty = float(quantity)
        entry = float(entry_price)
        sl = float(stop_loss)
        tp1 = float(take_profit_1)

        if qty <= 0 or entry <= 0:
            raise ValueError("الكمية وسعر الدخول يجب أن يكونا أكبر من الصفر")

        if sl <= 0 or sl >= entry:
            sl = round(entry * 0.985, 8)
        if tp1 <= entry:
            tp1 = round(entry * 1.025, 8)

        tp2 = float(take_profit_2) if (take_profit_2 and take_profit_2 > tp1) else round(entry + (tp1 - entry) * 1.6, 8)

        record: Dict[str, Any] = {
            "symbol": sym,
            "quantity": qty,
            "entry_price": round(entry, 8),
            "initial_stop_loss": round(sl, 8),
            "timeframe": timeframe,
            "strategy_revision": strategy_revision,
            "stop_loss": round(sl, 8),
            "take_profit_1": round(tp1, 8),
            "take_profit_2": round(tp2, 8),
            "highest_price": round(entry, 8),
            "last_price": round(entry, 8),
            "unrealized_pnl_pct": 0.0,
            "break_even_enabled": bool(break_even_enabled),
            "break_even_triggered": False,
            "trailing_stop_enabled": bool(trailing_stop_enabled),
            "trailing_stop_pct": round(min(max(float(trailing_stop_pct), 0.3), 10.0), 2),
            "status": "ACTIVE",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }

        self.positions[sym] = record
        self._save_state()
        logger.info(
            f"تم تفعيل مراقب الحماية للصفقة {sym}: دخول={entry} | SL={sl} | TP1={tp1}"
        )
        return record

    def remove_position(self, symbol: str) -> bool:
        sym = self._normalize_symbol(symbol)
        if sym in self.positions:
            del self.positions[sym]
            self._save_state()
            logger.info(f"تمت إزالة {sym} من مراقب الصفقات")
            return True
        return False

    def set_guard_enabled(self, enabled: bool) -> bool:
        self.guard_enabled = bool(enabled)
        self._save_state()
        return self.guard_enabled

    def get_status(self) -> Dict[str, Any]:
        return {
            "guard_enabled": self.guard_enabled,
            "is_running": self._task is not None and not self._task.done(),
            "active_count": len(self.positions),
            "positions": list(self.positions.values()),
            "recent_logs": self.execution_logs[-10:],
        }

    async def _execute_spot_sell_safe(self, symbol: str, quantity: float) -> Dict[str, Any]:
        """استدعاء آمن لمنفذ البيع الفوري على Testnet سواء كان متزامناً أو غير متزامن."""
        executor = SpotTestnetExecutor()
        try:
            for method_name in ("execute_market_sell", "execute_sell", "sell_market"):
                fn = getattr(executor, method_name, None)
                if not callable(fn):
                    continue
                sig = inspect.signature(fn)
                kwargs: Dict[str, Any] = {}
                if "symbol" in sig.parameters:
                    kwargs["symbol"] = symbol
                if "quantity" in sig.parameters:
                    kwargs["quantity"] = quantity
                if "confirmed" in sig.parameters:
                    kwargs["confirmed"] = True

                res = fn(**kwargs) if kwargs else fn(symbol, quantity)
                if inspect.isawaitable(res):
                    res = await res
                return res if isinstance(res, dict) else {"status": "FILLED", "raw": str(res)}
        finally:
            close_fn = getattr(executor, "close", None)
            if callable(close_fn):
                c_res = close_fn()
                if inspect.isawaitable(c_res):
                    await c_res

        raise RuntimeError("تعذر العثور على دالة البيع في SpotTestnetExecutor")

    async def evaluate_once(self) -> None:
        """فحص دوري واحد لجميع الصفقات المراقبة وتحديث Break-Even / Trailing Stop / Auto-Sell."""
        if not self.guard_enabled or not self.positions:
            return

        symbols = list(self.positions.keys())
        exchange = ccxt_async.binance({"enableRateLimit": True})
        try:
            for sym in symbols:
                pos = self.positions.get(sym)
                if not pos or pos.get("status") != "ACTIVE":
                    continue

                try:
                    ticker = await exchange.fetch_ticker(sym)
                    current_price = float(ticker.get("last") or ticker.get("close") or 0.0)
                    if current_price <= 0:
                        continue
                except Exception as exc:
                    logger.debug(f"تعذر جلب السعر اللحظي لـ {sym} في المراقب: {exc}")
                    continue

                entry = float(pos["entry_price"])
                sl = float(pos["stop_loss"])
                tp1 = float(pos["take_profit_1"])
                highest = max(float(pos.get("highest_price", entry)), current_price)
                pnl_pct = ((current_price - entry) / entry) * 100.0

                pos["last_price"] = round(current_price, 8)
                pos["highest_price"] = round(highest, 8)
                pos["unrealized_pnl_pct"] = round(pnl_pct, 2)
                pos["updated_at"] = datetime.now().isoformat(timespec="seconds")

                # 1. تفعيل تأمين نقطة الدخول (Break-Even) عند قطع 50% من المسافة نحو TP1
                if pos.get("break_even_enabled") and not pos.get("break_even_triggered"):
                    half_tp1 = entry + ((tp1 - entry) * 0.5)
                    if current_price >= half_tp1:
                        be_sl = round(entry * 1.0015, 8)
                        if be_sl > sl:
                            sl = be_sl
                            pos["stop_loss"] = sl
                            pos["break_even_triggered"] = True
                            logger.info(f"[Break-Even] تم تأمين نقطة الدخول لـ {sym} عند {sl}")

                # 2. تحديث الوقف المتحرك (Trailing Stop Loss) إذا كانت الصفقة رابحة
                if pos.get("trailing_stop_enabled") and current_price > entry * 1.003:
                    trail_pct = float(pos.get("trailing_stop_pct", 1.2))
                    candidate_trail_sl = round(highest * (1.0 - (trail_pct / 100.0)), 8)
                    if candidate_trail_sl > sl:
                        sl = candidate_trail_sl
                        pos["stop_loss"] = sl

                # 3. التحقق من تحقق وقف الخسارة أو جني الأرباح TP1
                exit_reason: Optional[str] = None
                if current_price <= sl:
                    exit_reason = "TRAILING_SL" if pos.get("break_even_triggered") or sl > float(pos["initial_stop_loss"]) else "STOP_LOSS"
                elif current_price >= tp1:
                    exit_reason = "TAKE_PROFIT_1"

                if exit_reason:
                    qty = float(pos["quantity"])
                    try:
                        sell_res = await self._execute_spot_sell_safe(sym, qty)
                        log_entry = {
                            "symbol": sym,
                            "reason": exit_reason,
                            "exit_price": round(current_price, 8),
                            "entry_price": entry,
                            "pnl_pct": round(pnl_pct, 2),
                            "quantity": qty,
                            "time": datetime.now().isoformat(timespec="seconds"),
                            "order_result": sell_res,
                        }
                        self.execution_logs.append(log_entry)
                        logger.info(
                            f"[Position Guard] تم إغلاق {sym} آلياً ({exit_reason}) عند {current_price} | PnL: {pnl_pct:.2f}%"
                        )
                        del self.positions[sym]
                    except Exception as sell_exc:
                        logger.error(f"فشل الإغلاق الآلي للصفقة {sym}: {sell_exc}")

            self._save_state()
        finally:
            await exchange.close()

    async def _run_loop(self) -> None:
        logger.info("تم تشغيل مراقب الصفقات وإدارة المخاطر في الخلفية.")
        while True:
            try:
                await self.evaluate_once()
            except Exception as exc:
                logger.error(f"خطأ في حلقة مراقب الصفقات: {exc}")
            await asyncio.sleep(self.check_interval_sec)

    def ensure_started(self) -> None:
        if self._task is None or self._task.done():
            try:
                loop = asyncio.get_running_loop()
                self._task = loop.create_task(self._run_loop())
            except RuntimeError:
                pass