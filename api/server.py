import asyncio
from datetime import datetime
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional

from notifications.telegram_bot_handler import InteractiveTelegramBot
from api.backtest_routes import router as backtest_router
from api.swing_routes import router as swing_router
from api.strategy_routes import router as strategy_router
from api.authentication import ApiAuthentication
from api.web_sessions import router as web_auth_router
from api.request_types import SpotRequest
from api.entry_context import EntryContext
from api.paper_five_routes import router as paper_five_router, start as start_paper_five, stop as stop_paper_five
from api.binance_account_routes import router as binance_account_router
from api.assistant_routes import router as assistant_router
from api.paper_trial_routes import router as paper_trial_router, start as start_paper_trial, stop as stop_paper_trial
from api.walk_forward_routes import router as walk_forward_router
from backtest.worker import WorkerBusy
from starlette.responses import JSONResponse
from strategy.parameters import normalize_symbol

import ccxt.async_support as ccxt_async
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
from pydantic import BaseModel, Field

from ai.predictor import SpotAIPredictor
from ai.model_metadata import predictor_threshold
from api.model_audit_routes import router as model_audit_router
import ai.trainer as ai_trainer_module
from analysis.coin_inspector import CoinInspector
from analysis.scanner import SpotMarketScanner
from config.settings import Settings
from core.logger import get_logger
from data.binance_client import BinanceDataClient
from execution.risk_manager import AdvancedRiskManager
from execution.testnet_executor import SpotTestnetExecutor
from notifications.telegram_notifier import TelegramNotifier
from storage.database import SignalDatabase
from storage.trade_ledger import TradeLedger

logger = get_logger("api_server")

app = FastAPI(
    title="Binance Spot Quantitative AI Trading API",
    version="3.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(ApiAuthentication)
app.include_router(web_auth_router)
app.include_router(backtest_router)
app.include_router(swing_router)
app.include_router(strategy_router)
app.include_router(walk_forward_router)
app.include_router(model_audit_router)
app.include_router(paper_five_router)
app.include_router(binance_account_router)
app.include_router(assistant_router)
app.include_router(paper_trial_router)

@app.exception_handler(WorkerBusy)
async def busy_worker_response(request, error):
    return JSONResponse({'detail': str(error)}, status_code=429)

_PREDICTOR_CACHE: Dict[str, tuple[float, SpotAIPredictor]] = {}

_training_state: Dict[str, Any] = {
    "is_training": False,
    "status": "idle",
    "timeframe": None,
    "message": "",
    "started_at": None,
    "finished_at": None,
}

_risk_manager = AdvancedRiskManager()

TRAINING_SYMBOLS: List[str] = [
    "BTC/USDT",
    "ETH/USDT",
    "SOL/USDT",
    "BNB/USDT",
    "XRP/USDT",
    "DOGE/USDT",
    "ADA/USDT",
    "AVAX/USDT",
    "LINK/USDT",
    "SUI/USDT",
]


_telegram_bot = InteractiveTelegramBot(api_base_url="http://127.0.0.1:8555")


@app.on_event("startup")
async def _on_startup() -> None:
    _risk_manager.ensure_started()
    _telegram_bot.ensure_started()
    start_paper_trial()
    start_paper_five()


@app.on_event('shutdown')
async def _stop_paper_trial() -> None:
    await stop_paper_trial()
    await stop_paper_five()

def _get_cached_predictor(timeframe: str) -> SpotAIPredictor:
    tf = "1m" if timeframe in {"1s", "5s", "15s", "30s"} else timeframe
    model_path = Path(f"models/spot_lgbm_{tf}.joblib")
    mtime = model_path.stat().st_mtime if model_path.exists() else -1.0

    cached = _PREDICTOR_CACHE.get(tf)
    if cached and cached[0] == mtime:
        return cached[1]

    predictor = SpotAIPredictor(timeframe=tf)
    _PREDICTOR_CACHE[tf] = (mtime, predictor)
    return predictor


class TrainRequest(BaseModel):
    timeframe: str = "1h"
    limit: int = 3555


class CoinInspectRequest(BaseModel):
    symbol: str
    timeframe: str = "1h"
    min_ai_confidence: Optional[float] = None


class ScannerRunRequest(BaseModel):
    timeframe: str = "1h"
    top_n: int = 35
    min_ai_confidence: Optional[float] = None
    notify_telegram: bool = True


class BuyProtection(BaseModel):
    model_config = {"allow_inf_nan": False, "extra": "forbid"}
    reference_entry: float = Field(gt=0)
    stop_loss: float = Field(gt=0)
    take_profit_1: float = Field(gt=0)
    take_profit_2: float | None = Field(default=None, gt=0)
    risk_pct: float = Field(default=1.5, gt=0, le=3)
    strategy_revision: int = Field(default=0, ge=0)
    break_even_enabled: bool = True
    trailing_stop_enabled: bool = True
    trailing_stop_pct: float = Field(default=1.2, ge=0.3, le=10)


class ExecuteBuyRequest(SpotRequest):
    protection: BuyProtection | None = None
    entry_context: EntryContext | None = None
    symbol: str
    usdt_amount: float = Field(..., gt=0)
    confirmed: bool = False


class ExecuteSellRequest(SpotRequest):
    symbol: str
    quantity: Optional[float] = None
    confirmed: bool = False


class PositionSizeRequest(SpotRequest):
    symbol: str
    entry_price: float = Field(..., gt=0)
    stop_loss: float = Field(..., gt=0)
    risk_pct: float = 1.5
    account_balance: Optional[float] = None


class GuardRegisterRequest(SpotRequest):
    entry_audit_id: str | None = None
    order_id: str | None = None
    symbol: str
    quantity: float = Field(..., gt=0)
    entry_price: float = Field(..., gt=0)
    stop_loss: float = Field(..., gt=0)
    take_profit_1: float = Field(..., gt=0)
    take_profit_2: Optional[float] = None
    break_even_enabled: bool = True
    trailing_stop_enabled: bool = True
    trailing_stop_pct: float = 1.2
    timeframe: Optional[str] = None
    strategy_revision: int = Field(default=0, ge=0)


class GuardToggleRequest(BaseModel):
    enabled: bool


@app.get("/health")
async def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "mode": "SPOT_ONLY",
        "release": "quant-wf-r1",
        "authentication": "required",
        "timestamp": datetime.now().isoformat(),
    }


async def _fetch_symbol_history_df(
    exchange: ccxt_async.binance,
    symbol: str,
    timeframe: str,
    target_candles: int = 1800,
) -> Optional[pd.DataFrame]:
    """سحب شموع تاريخية مقسمة على دفعات لعملة واحدة وتحويلها إلى DataFrame."""
    all_rows: List[List[Any]] = []
    since: Optional[int] = None
    remaining = min(max(target_candles, 600), 3000)

    # سحب دفعتين بحد أقصى 1000 شمعة لكل دفعة من الأقدم للأحدث
    tf_ms = int(exchange.parse_timeframe(timeframe) * 1000)
    now_ms = int(exchange.milliseconds())
    since = now_ms - (remaining * tf_ms)

    while remaining > 0:
        batch_limit = min(remaining, 1000)
        batch = await exchange.fetch_ohlcv(
            symbol,
            timeframe=timeframe,
            since=since,
            limit=batch_limit,
        )
        if not batch:
            break
        all_rows.extend(batch)
        last_ts = int(batch[-1][0])
        since = last_ts + tf_ms
        remaining -= len(batch)
        if len(batch) < batch_limit:
            break

    if len(all_rows) < 120:
        return None

    df = pd.DataFrame(
        [r[:6] for r in all_rows],
        columns=["timestamp", "open", "high", "low", "close", "volume"],
    )
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
    df.index = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df


async def _async_fetch_and_train(timeframe: str, limit: int) -> Any:
    trainer_cls = getattr(
        ai_trainer_module,
        "SpotAIModelTrainer",
        getattr(ai_trainer_module, "SpotAITrainer", None),
    )
    if trainer_cls is None:
        raise RuntimeError("لم يتم العثور على SpotAIModelTrainer في ai/trainer.py")

    exchange = ccxt_async.binance({"enableRateLimit": True})
    symbol_dfs: Dict[str, pd.DataFrame] = {}
    per_symbol_candles = min(max(limit // 2, 1200), 2000)

    try:
        for idx, sym in enumerate(TRAINING_SYMBOLS, start=1):
            _training_state["message"] = (
                f"جاري سحب البيانات التاريخية ({idx}/{len(TRAINING_SYMBOLS)}): {sym} على فريم {timeframe}..."
            )
            try:
                df = await _fetch_symbol_history_df(
                    exchange=exchange,
                    symbol=sym,
                    timeframe=timeframe,
                    target_candles=per_symbol_candles,
                )
                if df is not None and len(df) >= 120:
                    symbol_dfs[sym] = df
            except Exception as sym_exc:
                logger.warning(f"تخطي {sym} أثناء سحب بيانات التدريب: {sym_exc}")
    finally:
        await exchange.close()

    if len(symbol_dfs) < 3:
        raise RuntimeError("تعذر سحب بيانات كافية من بايننس لبدء التدريب.")

    _training_state["message"] = (
        f"تم تجهيز {len(symbol_dfs)} عملات — جاري تحسين Optuna وتدريب LightGBM + CatBoost + XGBoost لفريم {timeframe}..."
    )

    trainer = trainer_cls()
    horizon = 16 if timeframe in {"4h", "1d"} else 24
    return await asyncio.to_thread(
        trainer.train_from_datasets,
        symbol_dfs=symbol_dfs,
        timeframe=timeframe,
        horizon=horizon,
        n_trials=20,
    )


def _run_training_worker(timeframe: str, limit: int) -> None:
    try:
        _training_state.update(
            {
                "is_training": True,
                "status": "running",
                "timeframe": timeframe,
                "message": f"بدء تجهيز بيانات التدريب لفريم {timeframe}...",
                "started_at": datetime.now().isoformat(),
                "finished_at": None,
            }
        )

        metrics = asyncio.run(_async_fetch_and_train(timeframe=timeframe, limit=limit))

        _PREDICTOR_CACHE.pop(timeframe, None)
        _get_cached_predictor(timeframe)

        acc_str = f"{metrics.test_accuracy_pct:.1f}%"
        auc_str = f"{metrics.test_roc_auc:.3f}"
        thresh_str = f"{metrics.optimal_threshold_pct:.1f}%"

        _training_state.update(
            {
                "is_training": False,
                "status": "completed",
                "message": (
                    f"اكتمل تدريب نموذج AI لفريم {timeframe} بنجاح | "
                    f"الدقة: {acc_str} | AUC: {auc_str} | العتبة المثلى: {thresh_str}"
                ),
                "finished_at": datetime.now().isoformat(),
            }
        )
    except Exception as exc:
        logger.error(f"فشل تدريب نموذج AI لفريم {timeframe}: {exc}")
        _training_state.update(
            {
                "is_training": False,
                "status": "failed",
                "message": f"فشل التدريب: {exc}",
                "finished_at": datetime.now().isoformat(),
            }
        )


@app.post("/ai/train")
async def start_ai_training(req: TrainRequest) -> Dict[str, Any]:
    if _training_state["is_training"]:
        raise HTTPException(
            status_code=409,
            detail=f"يوجد تدريب قيد التنفيذ حالياً لفريم {_training_state['timeframe']}",
        )

    tf = req.timeframe.strip()
    if tf.endswith("s"):
        raise HTTPException(
            status_code=400,
            detail="فريمات الثواني تستخدم نموذج 1m تلقائياً؛ اختر 1m أو 15m أو 1h أو 4h للتدريب.",
        )

    thread = threading.Thread(
        target=_run_training_worker,
        args=(tf, req.limit),
        daemon=True,
    )
    thread.start()
    return {
        "status": "started",
        "timeframe": tf,
        "limit": req.limit,
    }


@app.get("/ai/train/status")
async def get_ai_training_status() -> Dict[str, Any]:
    return dict(_training_state)


@app.get("/ai/auto-training/status")
async def get_auto_training_status() -> Dict[str, Any]:
    from ai.auto_store import Store
    from ai.auto_policy import INTERVALS
    from config.settings import settings
    store = Store(settings.base_dir)
    from ai.training_presentation import present
    state = store.read()
    return {"interval_seconds": INTERVALS, "state": state, "presentation": present(state)}


@app.get("/ai/threshold/{timeframe}")
async def get_optimal_threshold(timeframe: str) -> Dict[str, Any]:
    predictor = _get_cached_predictor(timeframe)
    pct = predictor_threshold(predictor)
    return {
        "timeframe": timeframe,
        "optimal_threshold_pct": round(pct, 2),
        "model_loaded": bool(getattr(predictor, "is_ready", False)),
    }


@app.get("/ai/models")
async def list_ai_models() -> Dict[str, Any]:
    models_dir = Path("models")
    items = []
    if models_dir.exists():
        for f in sorted(models_dir.glob("spot_lgbm_*.joblib")):
            tf = f.stem.replace("spot_lgbm_", "")
            items.append(
                {
                    "timeframe": tf,
                    "file": f.name,
                    "size_kb": round(f.stat().st_size / 1024.0, 1),
                    "updated_at": datetime.fromtimestamp(f.stat().st_mtime).isoformat(),
                }
            )
    return {"models": items}


@app.post("/coin/inspect")
async def inspect_single_coin(req: CoinInspectRequest) -> Dict[str, Any]:
    client = BinanceDataClient()
    try:
        predictor = _get_cached_predictor(req.timeframe)
        min_conf = (req.min_ai_confidence / 100.0) if req.min_ai_confidence is not None else None
        inspector = CoinInspector(
            client=client,
            predictor=predictor,
            min_ai_confidence=min_conf,
        )
        return await inspector.inspect_coin(
            raw_symbol=req.symbol,
            timeframe=req.timeframe,
            min_ai_confidence=min_conf,
        )
    except Exception as exc:
        logger.error(f"خطأ أثناء فحص العملة {req.symbol}: {exc}")
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        close_fn = getattr(client, "close", None)
        if callable(close_fn):
            res = close_fn()
            if asyncio.iscoroutine(res):
                await res


@app.post("/scanner/run")
async def run_market_scanner(req: ScannerRunRequest) -> Dict[str, Any]:
    client = BinanceDataClient()
    try:
        predictor = _get_cached_predictor(req.timeframe)
        min_conf = (req.min_ai_confidence / 100.0) if req.min_ai_confidence is not None else None
        scanner = SpotMarketScanner(
            client=client,
            predictor=predictor,
            min_ai_confidence=min_conf,
        )
        signals = await scanner.scan_top_coins(
            timeframe=req.timeframe,
            top_n=req.top_n,
        )

        db = SignalDatabase()
        notifier = TelegramNotifier() if req.notify_telegram else None
        for sig in signals:
            try:
                db.save_signal(sig)
            except Exception:
                pass
            if notifier is not None:
                try:
                    await notifier.send_signal_alert(sig)
                except Exception:
                    pass

        default_thresh = float(
            getattr(predictor, "threshold", getattr(Settings, "AI_CONFIDENCE_THRESHOLD", 0.62))
        )
        applied_pct = (
            req.min_ai_confidence
            if req.min_ai_confidence is not None
            else (default_thresh * 100.0 if default_thresh <= 1.0 else default_thresh)
        )

        return {
            "timeframe": req.timeframe,
            "count": len(signals),
            "ai_model_loaded": bool(getattr(predictor, "is_ready", False)),
            "applied_threshold_pct": round(applied_pct, 2),
            "signals": signals,
        }
    except Exception as exc:
        logger.error(f"خطأ أثناء تشغيل الماسح: {exc}")
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        close_fn = getattr(client, "close", None)
        if callable(close_fn):
            res = close_fn()
            if asyncio.iscoroutine(res):
                await res


@app.get("/signals/history")
async def get_signals_history(limit: int = Query(default=25, ge=1, le=200)) -> Dict[str, Any]:
    db = SignalDatabase()
    rows = db.get_recent_signals(limit=limit)
    return {"signals": rows}


# ==================== مسارات المحفظة والتنفيذ الفوري (Testnet) ====================


@app.get("/testnet/balance")
async def get_testnet_balance() -> Dict[str, Any]:
    executor = SpotTestnetExecutor()
    try:
        bal = await executor.get_usdt_balance()
        return {"usdt_available": bal}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        await executor.close()


@app.get("/testnet/portfolio")
async def get_testnet_portfolio() -> Dict[str, Any]:
    executor = SpotTestnetExecutor()
    try:
        return await executor.get_portfolio_holdings()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        await executor.close()


@app.get("/testnet/trades")
async def get_testnet_trades(limit: int = Query(default=50, ge=1, le=200)) -> Dict[str, Any]:
    ledger = TradeLedger()
    return ledger.get_summary(limit=limit)


@app.post("/testnet/execute-buy")
async def execute_testnet_buy(req: ExecuteBuyRequest) -> Dict[str, Any]:
    if not req.confirmed:
        raise HTTPException(status_code=400, detail="يجب تأكيد أمر الشراء قبل التنفيذ.")
    try:
        symbol = normalize_symbol(req.symbol)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if _risk_manager.positions.get(symbol):
        raise HTTPException(status_code=409, detail='يوجد مركز محمي لهذه العملة؛ أُوقف الشراء الإضافي للحفاظ على الحماية.')
    ledger = TradeLedger()
    try:
        context = req.entry_context.model_dump(mode='json') if req.entry_context else None
        plan = req.protection
        if plan:
            if not (round(plan.stop_loss, 8) > 0 and round(plan.stop_loss, 8) <
                    round(plan.reference_entry, 8) < round(plan.take_profit_1, 8) and
                    (plan.take_profit_2 is None or round(plan.take_profit_2, 8) > round(plan.take_profit_1, 8))):
                raise ValueError("Invalid protection levels")
            if not _risk_manager.guard_enabled:
                raise ValueError("Guard disabled")
        audit_id = ledger.capture_entry(symbol, context, reserve=True)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    executor = None
    filled = False
    try:
        executor = SpotTestnetExecutor()
        if plan:
            balance = await executor.get_usdt_balance()

            def validate_price(price):
                if (not _risk_manager.guard_enabled or not plan.stop_loss < price < plan.take_profit_1
                        or abs(price / plan.reference_entry - 1) > 0.003):
                    raise ValueError("Price drift or guard state invalid")
                sizing = _risk_manager.calculate_position_size(
                    symbol, price, plan.stop_loss, balance, plan.risk_pct)
                if not 12 <= req.usdt_amount <= sizing["recommended_usdt"]:
                    raise ValueError("Order outside safe sizing limits")

            validate_price(plan.reference_entry)
        result = await executor.execute_market_buy(
            symbol=symbol, usdt_amount=req.usdt_amount, confirmed=True,
            **({"validate_price": validate_price} if plan else {}),
        )
        filled = True
        result['entry_audit_id'] = audit_id
        try:
            result['ledger_id'] = ledger.record_buy(
                order_id=str(result['order_id']), symbol=symbol,
                quantity=float(result['filled_qty']), price=float(result['avg_price']),
                spent_usdt=float(result['cost_usdt']), entry_audit_id=audit_id,
            )
            result['entry_audit_status'] = 'filled'
        except Exception:
            logger.error('Filled order could not be bound to entry audit %s', audit_id)
            result['entry_audit_status'] = 'binding_failed'
        result["protection_status"] = "pending"
        if plan:
            try:
                guard = await register_guarded_position(GuardRegisterRequest(
                    **plan.model_dump(exclude={"reference_entry", "risk_pct"}),
                    symbol=symbol, quantity=result["filled_qty"], entry_price=result["avg_price"],
                    entry_audit_id=audit_id, order_id=str(result["order_id"]),
                    timeframe=context.get("timeframe") if context else None))
                result["protection_status"] = guard["status"]
                result["protection_audit_status"] = guard["protection_audit_status"]
            except Exception:
                logger.critical("Filled buy requires guard reconciliation %s %s", symbol, audit_id)
                result["protection_status"] = "reconciliation_required"
        return result
    except Exception as exc:
        if getattr(executor, "buy_submitted", False) is True:
            logger.critical("Unconfirmed buy %s %s", symbol, audit_id)
            ledger.flag_uncertain(audit_id)
            raise HTTPException(409, "تحقق من نتيجة الأمر قبل إعادة المحاولة") from exc
        if not filled:
            ledger.fail_entry(audit_id)
        raise HTTPException(status_code=4 * 10**2, detail=str(exc)) from exc
    finally:
        if executor is not None:
            try:
                await executor.close()
            except Exception:
                logger.warning("Buy executor cleanup failed")


@app.post("/testnet/execute-sell")
async def execute_testnet_sell(req: ExecuteSellRequest) -> Dict[str, Any]:
    if not req.confirmed:
        raise HTTPException(status_code=400, detail="يجب تأكيد أمر البيع قبل التنفيذ.")
    executor = SpotTestnetExecutor()
    try:
        sell_qty = req.quantity
        if sell_qty is None or sell_qty <= 0:
            portfolio = await executor.get_portfolio_holdings()
            for h in portfolio.get("holdings", []):
                if h.get("symbol") == req.symbol.upper().strip():
                    sell_qty = float(h.get("free_qty", 0.0))
                    break
        if sell_qty is None or sell_qty <= 0:
            raise HTTPException(status_code=400, detail=f"لا توجد كمية متاحة للبيع للعملة {req.symbol}")

        result = await executor.execute_market_sell(
            symbol=req.symbol,
            quantity=sell_qty,
            confirmed=True,
        )
        try:
            ledger = TradeLedger()
            if hasattr(ledger, "record_trade"):
                ledger.record_trade(
                    order_id=str(result.get("order_id", "N/A")),
                    symbol=req.symbol,
                    side="SELL",
                    quantity=float(result.get("filled_qty", sell_qty)),
                    price=float(result.get("avg_price", 0.0)),
                    usdt_amount=float(result.get("received_usdt", 0.0)),
                )
        except Exception as log_exc:
            logger.debug(f"تخطي تسجيل البيع في السجل: {log_exc}")
        return result
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        await executor.close()


# ==================== مسارات إدارة المخاطر ومراقب الصفقات ====================


@app.post("/risk/position-size")
async def compute_position_size(req: PositionSizeRequest) -> Dict[str, Any]:
    balance = req.account_balance
    if balance is None:
        executor = SpotTestnetExecutor()
        try:
            balance = float(await executor.get_usdt_balance())
        except Exception as exc:
            raise HTTPException(status_code=503, detail="Account balance unavailable; sizing refused") from exc
        finally:
            await executor.close()

    try:
        return _risk_manager.calculate_position_size(
            symbol=req.symbol,
            entry_price=req.entry_price,
            stop_loss=req.stop_loss,
            account_balance_usdt=balance,
            risk_pct=req.risk_pct,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/risk/guard/status")
async def get_position_guard_status() -> Dict[str, Any]:
    _risk_manager.ensure_started()
    status = _risk_manager.get_status()
    alerts = TradeLedger().guard_alerts()
    return {**status, "protection_alerts": alerts, "pending_count": len(alerts)}


@app.post("/risk/guard/register")
async def register_guarded_position(req: GuardRegisterRequest) -> Dict[str, Any]:
    try:
        bound = req.entry_audit_id is not None or req.order_id is not None
        ledger = TradeLedger() if bound else None
        if bound:
            if not req.entry_audit_id or not req.order_id:
                raise ValueError('Both entry_audit_id and order_id are required')
            ledger.validate_guard_binding(
                entry_audit_id=req.entry_audit_id, order_id=req.order_id,
                symbol=req.symbol, timeframe=req.timeframe,
                quantity=req.quantity, entry_price=req.entry_price,
            )
        _risk_manager.ensure_started()
        if not _risk_manager.guard_enabled:
            raise ValueError("Guard disabled")
        record = _risk_manager.register_position(
            symbol=req.symbol,
            quantity=req.quantity,
            entry_price=req.entry_price,
            stop_loss=req.stop_loss,
            take_profit_1=req.take_profit_1,
            take_profit_2=req.take_profit_2,
            break_even_enabled=req.break_even_enabled,
            trailing_stop_enabled=req.trailing_stop_enabled,
            trailing_stop_pct=req.trailing_stop_pct,
            timeframe=req.timeframe,
            strategy_revision=req.strategy_revision,
        )
        audit_status = 'unbound'
        if ledger is not None:
            try:
                ledger.record_protection(req.entry_audit_id, record)
                audit_status = 'recorded'
            except Exception:
                logger.error('Protection registered but audit event failed for %s', req.entry_audit_id)
                audit_status = 'recording_failed'
        return {"status": "registered", "position": record, "protection_audit_status": audit_status}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.delete("/risk/guard/{symbol:path}")
async def remove_guarded_position(symbol: str) -> Dict[str, Any]:
    removed = _risk_manager.remove_position(symbol)
    return {"status": "removed" if removed else "not_found", "symbol": symbol}


@app.post("/risk/guard/toggle")
async def toggle_position_guard(req: GuardToggleRequest) -> Dict[str, Any]:
    _risk_manager.ensure_started()
    enabled = _risk_manager.set_guard_enabled(req.enabled)
    return {"guard_enabled": enabled}
