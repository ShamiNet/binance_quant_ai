import asyncio
import copy
from uuid import uuid4
from execution.costs import FEE, SLIPPAGE
from datetime import datetime
import inspect
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional
import ccxt.async_support as ccxt_async

from core.logger import get_logger
from execution.guard_metrics import enrich_guard_position, summarize_guard_portfolio
from execution.testnet_executor import SpotTestnetExecutor
from execution.guard_close import finalize_guard_close, confirmed_close_snapshot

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
        self.last_check_at: Optional[str] = None
        self._task: Optional[asyncio.Task] = None
        self.ledger = None
        self._evaluation_lock = asyncio.Lock()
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
                    for position in self.positions.values():
                        if position.get('status') == 'CLOSING' and not position.get('pending_close'):
                            position['status'] = 'CLOSURE_REVIEW'
                raw_logs = data.get("execution_logs", [])
                if isinstance(raw_logs, list):
                    self.execution_logs = raw_logs[-30:]
        except Exception as exc:
            logger.warning(f"تعذر قراءة ملف الصفقات المراقبة: {exc}")

    def _save_state(self) -> bool:
        try:
            payload = {
                "guard_enabled": self.guard_enabled,
                "positions": self.positions,
                "execution_logs": self.execution_logs[-30:],
            }
            temporary = self.storage_file.with_suffix('.tmp')
            temporary.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            temporary.replace(self.storage_file)
            return True
        except Exception as exc:
            logger.warning(f"تعذر حفظ ملف الصفقات المراقبة: {exc}")
            return False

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
        balance, entry, sl, clamped_risk, allocation = map(float, (
            account_balance_usdt, entry_price, stop_loss, risk_pct, max_allocation_pct))
        if not all(math.isfinite(v) for v in (balance, entry, sl, clamped_risk, allocation)):
            raise ValueError("Non-finite position sizing input")
        if balance <= 0 or not 0 < sl < entry:
            raise ValueError("Invalid balance, entry or stop loss")
        if not 0 < clamped_risk <= 10 or not 0 < allocation <= 100:
            raise ValueError("Invalid risk or allocation percentage")

        stop_distance = entry - sl
        stop_distance_pct = stop_distance / entry * 100.0
        risk_usdt = balance * clamped_risk / 100.0
        unit_cost = entry * (1 + SLIPPAGE) * (1 + FEE)
        unit_loss = unit_cost - sl * (1 - SLIPPAGE) * (1 - FEE)
        cap = entry * min(risk_usdt / unit_loss, balance * allocation / 100 / unit_cost)
        if cap < 12.0:
            raise ValueError("Safe allocation below minimum order size (12 USDT)")
        recommended_qty = math.floor(cap / entry * 1_000_000) / 1_000_000
        recommended_usdt = recommended_qty * entry
        if recommended_usdt < 12.0 or recommended_usdt > cap or recommended_qty * unit_loss > risk_usdt:
            raise ValueError("Rounded quantity violates order or risk limits")
        actual_risk_usdt = recommended_qty * unit_loss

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
        entry_audit_id: str | None = None,
        order_id: str | None = None,
        entry_cost_usdt: float | None = None,
        entry_cost_verified: bool = False,
    ) -> Dict[str, Any]:
        """تسجيل صفقة فورية في مراقب الحماية الآلي في الخلفية."""
        sym = self._normalize_symbol(symbol)
        if sym in self.positions:
            raise ValueError("An active guarded position already exists; protection was preserved.")
        qty = float(quantity)
        entry = float(entry_price)
        sl = float(stop_loss)
        tp1 = float(take_profit_1)

        if not all(math.isfinite(v) for v in (qty, entry, sl, tp1, float(trailing_stop_pct))):
            raise ValueError("Non-finite guard position input")
        if take_profit_2 is not None and not math.isfinite(float(take_profit_2)):
            raise ValueError("Non-finite second target")
        if qty <= 0 or entry <= 0:
            raise ValueError("الكمية وسعر الدخول يجب أن يكونا أكبر من الصفر")
        unit_cost = None if entry_cost_usdt is None else float(entry_cost_usdt) / qty
        if unit_cost is not None and (not math.isfinite(unit_cost) or unit_cost <= 0):
            raise ValueError('Invalid persisted entry cost')
        if entry_cost_verified and unit_cost is None:
            raise ValueError('Verified entry requires a cost basis')

        if not 0 < sl < entry < tp1:
            raise ValueError("Guard requires stop loss below entry and target above entry")
        tp2 = float(take_profit_2) if take_profit_2 is not None else round(entry + (tp1 - entry) * 1.6, 8)
        if not math.isfinite(tp2) or not tp2 > tp1:
            raise ValueError("Second target must exceed first target")
        if not 0 < round(sl, 8) < round(entry, 8) < round(tp1, 8) < round(tp2, 8):
            raise ValueError("Guard price levels collapse at storage precision")

        record: Dict[str, Any] = {
            "symbol": sym,
            "quantity": qty,
            "entry_price": round(entry, 8),
            "initial_stop_loss": round(sl, 8),
            "stop_history": [{'time': datetime.now().isoformat(timespec='seconds'),
                              'old_stop': None, 'new_stop': round(sl, 8), 'reason': 'INITIAL',
                              'market_price': entry, 'highest_price': entry}],
            "timeframe": timeframe,
            "strategy_revision": strategy_revision,
            "entry_audit_id": entry_audit_id,
            "order_id": order_id,
            "entry_unit_cost_usdt": unit_cost,
            "entry_cost_verified": bool(entry_cost_verified),
            "stop_loss": round(sl, 8),
            "take_profit_1": round(tp1, 8),
            "take_profit_2": round(tp2, 8),
            "highest_price": round(entry, 8),
            "lowest_price": round(entry, 8),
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
        if not self._save_state():
            self.positions.pop(sym, None)
            raise RuntimeError("Guard registration could not be persisted")
        logger.info(
            f"تم تفعيل مراقب الحماية للصفقة {sym}: دخول={entry} | SL={sl} | TP1={tp1}"
        )
        return enrich_guard_position(record)

    def remove_position(self, symbol: str) -> bool:
        sym = self._normalize_symbol(symbol)
        if sym in self.positions:
            if self.positions[sym].get('status')!='ACTIVE' or self.positions[sym].get('close_request'):
                raise ValueError('Closing position must be reconciled before removing protection')
            original=self.positions[sym]
            del self.positions[sym]
            if not self._save_state():
                self.positions[sym]=original
                raise RuntimeError('Guard removal could not be persisted')
            logger.info(f"تمت إزالة {sym} من مراقب الصفقات")
            return True
        return False

    def set_guard_enabled(self, enabled: bool) -> bool:
        self.guard_enabled = bool(enabled)
        self._save_state()
        return self.guard_enabled

    def get_status(self) -> Dict[str, Any]:
        enriched = [enrich_guard_position(p) for p in self.positions.values()]
        logs = [confirmed_close_snapshot(log) for log in self.execution_logs]
        return {
            "guard_enabled": self.guard_enabled,
            "is_running": self._task is not None and not self._task.done(),
            "active_count": len(enriched),
            "check_interval_sec": self.check_interval_sec,
            "last_check_at": self.last_check_at,
            "summary": summarize_guard_portfolio(enriched, logs),
            "positions": enriched,
            "recent_logs": logs[-10:],
        }

    async def _execute_spot_sell_safe(self, symbol: str, quantity: float, client_order_id=None) -> Dict[str, Any]:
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
                if client_order_id is not None:
                    if 'client_order_id' not in sig.parameters and not any(
                            p.kind == p.VAR_KEYWORD for p in sig.parameters.values()):
                        raise RuntimeError('Sell transport cannot preserve order identity')
                    kwargs['client_order_id'] = client_order_id

                res = fn(**kwargs) if kwargs else fn(symbol, quantity)
                if inspect.isawaitable(res):
                    res = await res
                return res if isinstance(res, dict) else {"status": "FILLED", "raw": str(res)}
        finally:
            close_fn = getattr(executor, "close", None)
            if callable(close_fn):
                try:
                    c_res = close_fn()
                    if inspect.isawaitable(c_res):
                        await c_res
                except Exception:
                    logger.warning('Sell executor cleanup failed; confirmed result retained')

        raise RuntimeError("تعذر العثور على دالة البيع في SpotTestnetExecutor")

    async def reconcile_close(self, symbol):
        """Query a persisted closing order only; never submit or cancel a sale."""
        async with self._evaluation_lock:
            symbol = self._normalize_symbol(symbol)
            position = self.positions.get(symbol)
            if position is None:
                return {'status': 'already_resolved'}
            if position.get('status') not in ('CLOSING', 'CLOSURE_REVIEW'):
                raise ValueError('Position is not awaiting reconciliation')
            request = position.get('close_request')
            if request and request.get('manual_request_id'):
                raise ValueError('Use manual sale reconciliation for this order')
            if not position.get('pending_close'):
                if not request:
                    raise ValueError('Legacy closing order has no persisted identity; manual review required')
                executor = SpotTestnetExecutor()
                try:
                    result = await executor.lookup_sell(symbol, request['client_order_id'])
                finally:
                    try:
                        await executor.close()
                    except Exception:
                        logger.warning('Sell query cleanup failed')
                if result['status'] == 'confirmed_empty':
                    original = copy.deepcopy(position)
                    position['status'] = 'ACTIVE'
                    position.pop('close_request', None)
                    if not self._save_state():
                        self.positions[symbol] = original
                        raise RuntimeError('Empty sell reconciliation could not be persisted')
                    return {'status': 'confirmed_empty'}
                position['pending_close'] = dict(reason=request['reason'], trigger_price=request['trigger_price'],
                                                 order_result=result)
            position['status'] = 'CLOSING'
            if not self._save_state():
                raise RuntimeError('Sell evidence could not be persisted')
            original = copy.deepcopy(position)
            try:
                closed = finalize_guard_close(self, symbol, position)
                if not self._save_state():
                    raise RuntimeError('Sell reconciliation state could not be persisted')
            except BaseException:
                self.positions[symbol] = original
                raise
            return dict(status='resolved', order_id=closed['order_result']['order_id'],
                        remaining_quantity=self.positions.get(symbol, {}).get('quantity', 0.))

    async def evaluate_once(self) -> None:
        async with self._evaluation_lock:
            await self._evaluate_once()

    async def _evaluate_once(self) -> None:
        """فحص دوري واحد لجميع الصفقات المراقبة وتحديث Break-Even / Trailing Stop / Auto-Sell."""
        self.last_check_at = datetime.now().isoformat(timespec="seconds")
        if not self.guard_enabled or not self.positions:
            return

        symbols = list(self.positions.keys())
        exchange = ccxt_async.binance({"enableRateLimit": True})
        exchange.set_sandbox_mode(True)
        try:
            tickers_map: Dict[str, Dict[str, Any]] = {}
            if len(symbols) > 1:
                try:
                    fetched = await exchange.fetch_tickers(symbols)
                    if isinstance(fetched, dict):
                        tickers_map = fetched
                except Exception:
                    tickers_map = {}

            for sym in symbols:
                pos = self.positions.get(sym)
                if pos and (pos.get('close_request') or {}).get('manual_request_id'):
                    continue  # Durable manual-sale journal owns completion/reconciliation.
                if pos and pos.get('pending_close') and pos.get('status') == 'CLOSING':
                    original = copy.deepcopy(pos)
                    try:
                        finalize_guard_close(self, sym, pos)
                        if not self._save_state():
                            raise RuntimeError('Close state persistence failed')
                    except Exception:
                        self.positions[sym] = original
                        logger.error('Pending guard close requires bookkeeping or reconciliation: %s', sym)
                    continue
                if not pos or pos.get("status") != "ACTIVE":
                    continue

                try:
                    ticker = tickers_map.get(sym) or await exchange.fetch_ticker(sym)
                    current_price = float(ticker.get("last") or ticker.get("close") or 0.0)
                    if not math.isfinite(current_price) or current_price <= 0:
                        continue
                except Exception as exc:
                    logger.debug(f"تعذر جلب السعر اللحظي لـ {sym} في المراقب: {exc}")
                    continue

                entry = float(pos["entry_price"])
                sl = float(pos["stop_loss"])
                tp1 = float(pos["take_profit_1"])
                qty = float(pos["quantity"])
                highest = max(float(pos.get("highest_price", entry)), current_price)
                lowest = min(float(pos.get("lowest_price", entry)), current_price)
                pnl_pct = ((current_price - entry) / entry) * 100.0
                pnl_usdt = (current_price - entry) * qty
                bid_p = float(ticker.get("bid") or 0.0)
                ask_p = float(ticker.get("ask") or 0.0)
                spread_pct = ((ask_p - bid_p) / ask_p * 100.0) if (ask_p > 0 and bid_p > 0 and ask_p >= bid_p) else 0.0

                pos["last_price"] = round(current_price, 8)
                pos["highest_price"] = round(highest, 8)
                pos["lowest_price"] = round(lowest, 8)
                pos["unrealized_pnl_pct"] = round(pnl_pct, 2)
                pos["unrealized_pnl_usdt"] = round(pnl_usdt, 2)
                pos["change_24h_pct"] = round(float(ticker.get("percentage") or 0.0), 2)
                pos["high_24h"] = round(float(ticker.get("high") or 0.0), 8)
                pos["low_24h"] = round(float(ticker.get("low") or 0.0), 8)
                pos["quote_volume_24h"] = round(float(ticker.get("quoteVolume") or 0.0), 2)
                pos["bid_price"] = round(bid_p, 8)
                pos["ask_price"] = round(ask_p, 8)
                pos["spread_pct"] = round(spread_pct, 4)
                pos["updated_at"] = datetime.now().isoformat(timespec="seconds")

                # 1. تفعيل تأمين نقطة الدخول (Break-Even) عند قطع 50% من المسافة نحو TP1
                if pos.get("break_even_enabled") and not pos.get("break_even_triggered"):
                    half_tp1 = entry + ((tp1 - entry) * 0.5)
                    if current_price >= half_tp1:
                        be_sl = self._estimated_break_even(entry, pos.get('entry_unit_cost_usdt'))
                        if sl < be_sl < current_price:
                            self._remember_stop(pos, sl, be_sl, 'BREAK_EVEN', current_price, highest)
                            sl = be_sl
                            pos["stop_loss"] = sl
                            pos["break_even_triggered"] = True
                            logger.info(f"[Break-Even] تم تأمين نقطة الدخول لـ {sym} عند {sl}")

                # 2. تحديث الوقف المتحرك (Trailing Stop Loss) إذا كانت الصفقة رابحة
                if pos.get("trailing_stop_enabled") and current_price > entry * 1.003:
                    trail_pct = float(pos.get("trailing_stop_pct", 1.2))
                    candidate_trail_sl = round(highest * (1.0 - (trail_pct / 100.0)), 8)
                    if candidate_trail_sl >= self._estimated_break_even(entry, pos.get('entry_unit_cost_usdt')) and sl < candidate_trail_sl < current_price:
                        self._remember_stop(pos, sl, candidate_trail_sl, 'TRAILING', current_price, highest)
                        sl = candidate_trail_sl
                        pos["stop_loss"] = sl
                        pos['trailing_stop_triggered'] = True

                # 3. التحقق من تحقق وقف الخسارة أو جني الأرباح TP1
                exit_reason: Optional[str] = None
                if current_price <= sl:
                    exit_reason = ('TRAILING_SL' if pos.get('trailing_stop_triggered') else
                                   'BREAK_EVEN_SL' if pos.get('break_even_triggered') else 'STOP_LOSS')
                elif current_price >= tp1:
                    exit_reason = "TAKE_PROFIT_1"

                if exit_reason:
                    qty = float(pos["quantity"])
                    pos['status'] = 'CLOSING'
                    pos['close_request'] = dict(client_order_id='ers'+uuid4().hex,
                                                reason=exit_reason, trigger_price=current_price, quantity=qty)
                    if not self._save_state():
                        pos['status'] = 'ACTIVE'
                        continue
                    try:
                        sell_res = await self._execute_spot_sell_safe(sym, qty, pos['close_request']['client_order_id'])
                        pos['pending_close'] = {'reason': exit_reason, 'trigger_price': current_price,
                                                'order_result': sell_res}
                        if not self._save_state():
                            raise RuntimeError('Filled order retained in memory; persistent state needs repair')
                        before_close = copy.deepcopy(pos)
                        try:
                            log_entry = finalize_guard_close(self, sym, pos)
                            if not self._save_state():
                                raise RuntimeError('Final close state persistence failed')
                        except BaseException:
                            self.positions[sym] = before_close
                            pos = before_close
                            raise
                        logger.info('Guard close recorded for %s at actual fill %s', sym, log_entry['exit_price'])
                    except Exception as sell_exc:
                        if not pos.get('pending_close'):
                            pos['status'] = 'CLOSURE_REVIEW'
                        logger.error(f"فشل الإغلاق الآلي للصفقة {sym}: {sell_exc}")

            self._save_state()
        finally:
            await exchange.close()

    @staticmethod
    def _estimated_break_even(entry: float, entry_unit_cost=None) -> float:
        # Entry is the actual fill; do not charge entry slippage twice.
        fee = FEE
        exit_slippage = SLIPPAGE
        cost = float(entry_unit_cost) if entry_unit_cost is not None else entry * (1 + fee)
        if not math.isfinite(cost) or cost <= 0:
            raise ValueError('Invalid entry cost basis')
        return math.ceil(cost / ((1 - fee) * (1 - exit_slippage)) * 1e8) / 1e8

    @staticmethod
    def _remember_stop(position, previous, current, reason, market_price, highest):
        position.setdefault('stop_history', []).append({
            'time': datetime.now().isoformat(timespec='seconds'),
            'old_stop': previous, 'new_stop': current, 'reason': reason,
            'market_price': market_price, 'highest_price': highest,
        })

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
