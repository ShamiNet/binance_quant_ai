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
from execution.portfolio_budget import validate_portfolio_budget
from execution.manual_sell import ManualSellService, ManualSellUncertain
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
from pydantic import BaseModel, Field, model_validator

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


@app.on_event("shutdown")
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

    @model_validator(mode='after')
    def valid_levels(self):
        if not (0 < round(self.stop_loss, 8) < round(self.reference_entry, 8)
                < round(self.take_profit_1, 8)):
            raise ValueError('Invalid protection levels')
        if self.take_profit_2 is not None and round(self.take_profit_2, 8) <= round(self.take_profit_1, 8):
            raise ValueError('Second target must exceed first target')
        return self


class ExecuteBuyRequest(SpotRequest):
    protection: BuyProtection
    entry_context: EntryContext | None = None
    symbol: str
    usdt_amount: float = Field(..., gt=0)
    confirmed: bool = False


class ExecuteSellReconcileRequest(BaseModel):
    request_id: str = Field(pattern=r'^[a-f0-9]{32}$')


class ExecuteSellRequest(SpotRequest):
    request_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    symbol: str
    quantity: Optional[float] = Field(default=None, gt=0)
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
        audit_id = ledger.capture_entry(symbol, context, reserve=True, buy_plan={
            'protection': plan.model_dump(), 'usdt_amount': req.usdt_amount,
            'timeframe': context.get('timeframe') if context else None,
        })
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
                validate_portfolio_budget(_risk_manager.positions, balance, req.usdt_amount,
                                          price, plan.stop_loss)

            validate_price(plan.reference_entry)
        result = await executor.execute_market_buy(
            symbol=symbol, usdt_amount=req.usdt_amount, confirmed=True,
            client_order_id='erq'+audit_id,
            **({"validate_price": validate_price} if plan else {}),
        )
        filled = True
        ledger.preserve_buy_receipt(audit_id, result)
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
    except asyncio.CancelledError:
        if getattr(executor, 'buy_submitted', False) is True or filled:
            ledger.flag_uncertain(audit_id)
        else:
            ledger.fail_entry(audit_id)
        raise
    except Exception as exc:
        if getattr(executor, "buy_submitted", False) is True or filled:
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


class ReconcileBuyRequest(BaseModel):
    entry_audit_id: str = Field(pattern=r'^[a-f0-9]{32}$')


_buy_reconciliation_lock = asyncio.Lock()


@app.post('/testnet/reconcile-buy')
async def reconcile_testnet_buy(req: ReconcileBuyRequest):
    """Recover an existing fill and protection; this route never calls a buy method."""
    async with _buy_reconciliation_lock:
        ledger = TradeLedger()
        executor = None
        try:
            recovery = ledger.buy_recovery(req.entry_audit_id)
            if not recovery['reserved']:
                if recovery['status'] == 'filled':
                    return dict(status='already_resolved', entry_audit_id=req.entry_audit_id)
                raise ValueError('Order reservation is no longer active')
            result = recovery['receipt']
            if result is None:
                executor = SpotTestnetExecutor()
                result = await executor.lookup_buy(recovery['symbol'], recovery['plan']['client_order_id'])
                if result['status'] == 'confirmed_empty':
                    ledger.fail_entry(req.entry_audit_id)
                    return dict(status='confirmed_empty', entry_audit_id=req.entry_audit_id)
                ledger.preserve_buy_receipt(req.entry_audit_id, result)
            if recovery['status'] == 'pending':
                ledger.record_buy(str(result['order_id']), recovery['symbol'], result['filled_qty'],
                                  result['avg_price'], result['cost_usdt'], entry_audit_id=req.entry_audit_id)
            plan = BuyProtection(**recovery['plan']['protection'])
            symbol = recovery['symbol']
            if not _risk_manager.guard_enabled:
                raise ValueError('Guard disabled; reservation retained')
            if symbol in _risk_manager.positions:
                existing = _risk_manager.positions[symbol]
                for key, value in dict(quantity=result['filled_qty'], entry_price=result['avg_price'],
                                       initial_stop_loss=plan.stop_loss, take_profit_1=plan.take_profit_1,
                                       entry_audit_id=req.entry_audit_id, order_id=str(result['order_id'])).items():
                    if existing.get(key) != value:
                        raise ValueError('Conflicting active guard; manual reconciliation required')
                if not _risk_manager._save_state():
                    raise ValueError('Guard persistence is unconfirmed')
                ledger.record_protection(req.entry_audit_id, existing)
                return dict(status='filled', protection_status='registered', protection_audit_status='recorded')
            guard = await register_guarded_position(GuardRegisterRequest(
                **plan.model_dump(exclude={'reference_entry', 'risk_pct'}), symbol=symbol,
                quantity=result['filled_qty'], entry_price=result['avg_price'],
                entry_audit_id=req.entry_audit_id, order_id=str(result['order_id']),
                timeframe=recovery['plan']['timeframe']))
            return dict(status='filled', protection_status=guard['status'],
                        protection_audit_status=guard['protection_audit_status'], entry_audit_id=req.entry_audit_id)
        except Exception as exc:
            # Missing/late order responses never authorize a new order or clear a reservation.
            logger.warning('Buy reconciliation remains unresolved: %s', req.entry_audit_id)
            raise HTTPException(409, 'تسوية الأمر لم تكتمل؛ لا تكرر الشراء.') from exc
        finally:
            if executor is not None:
                try:
                    await executor.close()
                except Exception:
                    logger.warning('Reconciliation transport cleanup failed')


@app.post("/testnet/execute-sell")
async def execute_testnet_sell(req: ExecuteSellRequest) -> Dict[str, Any]:
    if not req.confirmed:
        raise HTTPException(400, "يجب تأكيد البيع قبل التنفيذ.")
    try:
        service = ManualSellService(TradeLedger(), _risk_manager, SpotTestnetExecutor)
        return await service.execute(req.symbol, req.quantity, req.request_id)
    except ManualSellUncertain as exc:
        raise HTTPException(409, dict(code='sell_reconciliation_required', request_id=req.request_id,
                                     message='راجع نتيجة البيع دون إعادة إرسال الأمر.')) from exc
    except Exception as exc:
        logger.warning('Manual sale rejected before confirmed settlement')
        raise HTTPException(400, 'تعذر قبول طلب البيع؛ راجع الكمية وحالة الأوامر.') from exc


@app.post('/testnet/reconcile-sell')
async def reconcile_manual_sell(req: ExecuteSellReconcileRequest):
    try:
        service = ManualSellService(TradeLedger(), _risk_manager, SpotTestnetExecutor)
        return await service.reconcile(req.request_id)
    except Exception as exc:
        raise HTTPException(409, dict(code='sell_reconciliation_required', request_id=req.request_id,
                                     message='تسوية البيع لم تكتمل؛ لا تكرر البيع.')) from exc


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
    ledger = TradeLedger()
    manual = ledger.manual_sell_alerts()
    alerts = ledger.guard_alerts()+manual
    return {**status, "protection_alerts": alerts, "manual_sell_alerts": manual, "pending_count": len(alerts)}


@app.get('/monitoring/status')
async def passive_monitoring_status():
    from analysis.operational_status import operational_status, pending_buys, pending_manual_sells
    from config.settings import settings
    from api import paper_trial_routes as fifteen, paper_five_routes as five
    def worker(module, interval):
        task = module._task
        return (module._engine.state if module._engine is not None else None,
                task is not None and not task.done(), interval)
    return operational_status(worker(fifteen,30), worker(five,10),
        dict(positions=_risk_manager.positions,guard_enabled=_risk_manager.guard_enabled),
        pending_buys(settings.base_dir/'quant_signals.db'),
        manual_pending=pending_manual_sells(settings.base_dir/'quant_signals.db'))


@app.get('/reports/pnl')
async def verified_pnl_report():
    from analysis.operational_status import period_pnl
    from config.settings import settings
    return period_pnl(settings.base_dir/'quant_signals.db')


@app.post('/risk/guard/reconcile-sell')
async def reconcile_guard_sell(req: SpotRequest):
    try:
        return await _risk_manager.reconcile_close(req.symbol)
    except Exception as exc:
        logger.warning('Guard sell reconciliation remains unresolved for %s', req.symbol)
        raise HTTPException(409, 'تسوية البيع لم تكتمل؛ لا تكرر البيع.') from exc


@app.post("/risk/guard/register")
async def register_guarded_position(req: GuardRegisterRequest) -> Dict[str, Any]:
    async with _risk_manager._evaluation_lock:
        return await _register_guarded_position_unlocked(req)


async def _register_guarded_position_unlocked(req: GuardRegisterRequest) -> Dict[str, Any]:
    try:
        bound = req.entry_audit_id is not None or req.order_id is not None
        ledger = TradeLedger()
        cost_binding = {}
        if bound:
            if not req.entry_audit_id or not req.order_id:
                raise ValueError('Both entry_audit_id and order_id are required')
            cost_binding = ledger.validate_guard_binding(
                entry_audit_id=req.entry_audit_id, order_id=req.order_id,
                symbol=req.symbol, timeframe=req.timeframe,
                quantity=req.quantity, entry_price=req.entry_price,
            )
        if ledger.manual_sell_pending(req.symbol):
            raise ValueError('Manual sale must be reconciled before changing protection')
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
            entry_audit_id=req.entry_audit_id,
            order_id=req.order_id,
            **cost_binding,
        )
        audit_status = 'unbound'
        if bound:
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
    async with _risk_manager._evaluation_lock:
        try:
            if TradeLedger().manual_sell_pending(normalize_symbol(symbol)):
                raise ValueError('Manual sale is still pending')
            removed = _risk_manager.remove_position(symbol)
        except Exception as exc:
            raise HTTPException(409, 'تعذر إزالة حماية مرتبطة بأمر معلق أو حفظ الحالة.') from exc
    return {"status": "removed" if removed else "not_found", "symbol": symbol}


@app.post("/risk/guard/toggle")
async def toggle_position_guard(req: GuardToggleRequest) -> Dict[str, Any]:
    async with _risk_manager._evaluation_lock:
        _risk_manager.ensure_started()
        enabled = _risk_manager.set_guard_enabled(req.enabled)
    return {"guard_enabled": enabled}
