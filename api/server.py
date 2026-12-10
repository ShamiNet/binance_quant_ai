from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from ai.predictor import SpotAIPredictor
from analysis.coin_inspector import CoinInspector
from analysis.scanner import SpotMarketScanner
from config.settings import settings
from core.logger import get_logger
from data.binance_client import BinanceDataClient
from execution.testnet_executor import SpotTestnetExecutor
from notifications.telegram_notifier import TelegramNotifier
from storage.database import SignalDatabase
from storage.trade_ledger import TradeLedger

logger = get_logger("api.server")

app = FastAPI(
    title="Binance Spot Quant & AI API",
    description="واجهة برمجية للتحليل الكمي، توقعات الذكاء الاصطناعي المجمّعة، والتنفيذ الفوري الآمن (Spot Only)",
    version="1.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ذاكرة مؤقتة للنماذج المحملة مع تتبع وقت التعديل لإعادة التحميل التلقائي عند التحديث
_PREDICTOR_CACHE: dict[str, tuple[float, SpotAIPredictor]] = {}


def get_cached_predictor(timeframe: str) -> SpotAIPredictor:
    tf = timeframe.strip().lower()
    model_path = settings.base_dir / "models" / f"spot_lgbm_{tf}.joblib"
    mtime = model_path.stat().st_mtime if model_path.exists() else -1.0

    cached = _PREDICTOR_CACHE.get(tf)
    if cached is not None and cached[0] == mtime:
        return cached[1]

    predictor = SpotAIPredictor(timeframe=tf)
    _PREDICTOR_CACHE[tf] = (mtime, predictor)
    return predictor


class ScanRequest(BaseModel):
    timeframe: str = Field(default="1h", description="الفريم الزمني (مثال: 15m, 1h, 4h)")
    top_n: int = Field(default=25, ge=1, le=100, description="عدد أعلى العملات سيولة")
    min_ai_confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="اتركه فارغاً لاستخدام العتبة المثلى للنموذج تلقائياً",
    )
    notify_telegram: bool = Field(default=True, description="إرسال الفرص الجديدة لتيليجرام")


class CoinInspectRequest(BaseModel):
    symbol: str = Field(..., description="رمز العملة مثل SOL/USDT أو SOL")
    timeframe: str = Field(default="1h", description="الفريم الزمني (15m, 1h, 4h, 1d)")
    min_ai_confidence: float | None = Field(default=None, ge=0.0, le=100.0)


class ExecuteOrderRequest(BaseModel):
    symbol: str = Field(..., description="زوج العملة الفوري (مثال: BTC/USDT)")
    usdt_amount: float = Field(..., gt=10.0, description="المبلغ بالدولار التجريبي (الحد الأدنى 11$)")
    confirmed: bool = Field(..., description="يجب أن يكون True لتأكيد تنفيذ أمر الشراء")


class SellOrderRequest(BaseModel):
    symbol: str = Field(..., description="زوج العملة الفوري (مثال: BTC/USDT)")
    quantity: float = Field(..., gt=0.0, description="الكمية المراد بيعها")
    confirmed: bool = Field(..., description="يجب أن يكون True لتأكيد تنفيذ أمر البيع")


class TrainModelRequest(BaseModel):
    timeframe: str = Field(default="1m", description="مثال: 1m, 15m, 1h, 4h")
    limit: int = Field(default=3555, ge=500, le=10000)


_training_state: dict[str, Any] = {
    "is_training": False,
    "timeframe": None,
    "status": "idle",
    "message": "",
}


async def _run_training_task(timeframe: str, limit: int) -> None:
    global _training_state
    _training_state = {
        "is_training": True,
        "timeframe": timeframe,
        "status": "running",
        "message": f"جاري تدريب نموذج LightGBM على فريم {timeframe} ({limit} شمعة)...",
    }
    try:
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "train_ai.py",
            "--timeframe",
            timeframe,
            "--limit",
            str(limit),
            cwd=str(settings.base_dir),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await process.communicate()
        if process.returncode == 0:
            _PREDICTOR_CACHE.pop(timeframe, None)
            _training_state = {
                "is_training": False,
                "timeframe": timeframe,
                "status": "completed",
                "message": f"اكتمل تدريب نموذج AI لفريم {timeframe} بنجاح وأصبح نشطاً الآن!",
            }
        else:
            err_lines = stderr.decode("utf-8", errors="ignore").strip().splitlines()
            last_err = err_lines[-1] if err_lines else "خطأ غير معروف أثناء التدريب"
            _training_state = {
                "is_training": False,
                "timeframe": timeframe,
                "status": "failed",
                "message": f"فشل التدريب ({timeframe}): {last_err}",
            }
    except Exception as exc:
        _training_state = {
            "is_training": False,
            "timeframe": timeframe,
            "status": "failed",
            "message": f"تعذر تشغيل التدريب: {exc}",
        }


@app.get("/health")
async def health_check() -> dict[str, Any]:
    return {
        "status": "online",
        "mode": "SPOT_ONLY",
        "testnet_enabled": settings.binance_testnet,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


@app.post("/ai/train")
async def start_ai_training(req: TrainModelRequest) -> dict[str, Any]:
    if _training_state.get("is_training"):
        raise HTTPException(
            status_code=409,
            detail=f"يوجد تدريب قيد التنفيذ حالياً على فريم {_training_state.get('timeframe')}.",
        )

    tf = req.timeframe.strip().lower()
    if tf.endswith("s"):
        raise HTTPException(
            status_code=400,
            detail="فريمات الثواني لا تدعم التدريب المستقل؛ اختر فريم 1m أو 15m أو 1h.",
        )

    asyncio.create_task(_run_training_task(timeframe=tf, limit=req.limit))
    return {"started": True, "timeframe": tf, "limit": req.limit}


@app.get("/ai/train/status")
async def get_ai_training_status() -> dict[str, Any]:
    return _training_state


@app.get("/ai/threshold/{timeframe}")
async def get_ai_optimal_threshold(timeframe: str) -> dict[str, Any]:
    predictor = get_cached_predictor(timeframe)
    return {
        "timeframe": predictor.timeframe,
        "model_loaded": predictor.is_ready,
        "optimal_threshold_pct": predictor.optimal_threshold_pct or 42.0,
    }


@app.get("/ai/models")
async def list_ai_models() -> dict[str, Any]:
    timeframes = ["1m", "5m", "15m", "1h", "4h", "1d"]
    models_info: list[dict[str, Any]] = []
    for tf in timeframes:
        pred = get_cached_predictor(tf)
        models_info.append(
            {
                "timeframe": tf,
                "model_loaded": pred.is_ready,
                "optimal_threshold_pct": pred.optimal_threshold_pct or 42.0,
            }
        )
    return {"models": models_info}


@app.get("/signals/history")
async def get_signals_history(limit: int = 25) -> dict[str, Any]:
    db = SignalDatabase()
    records = db.get_recent_signals(limit=limit)
    return {"count": len(records), "signals": records}


@app.get("/testnet/balance")
async def get_testnet_balance() -> dict[str, Any]:
    try:
        async with SpotTestnetExecutor() as executor:
            usdt_free = await executor.get_usdt_balance()
            return {
                "account_type": "SPOT_TESTNET",
                "usdt_available": round(usdt_free, 4),
            }
    except Exception as exc:
        logger.error("خطأ أثناء قراءة رصيد Testnet: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/testnet/portfolio")
async def get_testnet_portfolio() -> dict[str, Any]:
    try:
        async with SpotTestnetExecutor() as executor:
            return await executor.get_portfolio_holdings()
    except Exception as exc:
        logger.error("خطأ أثناء جلب بيانات المحفظة: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/coin/inspect")
async def inspect_single_coin(req: CoinInspectRequest) -> dict[str, Any]:
    predictor = get_cached_predictor(req.timeframe)
    try:
        async with BinanceDataClient(use_auth=False) as client:
            inspector = CoinInspector(
                client=client,
                predictor=predictor,
                min_ai_confidence=req.min_ai_confidence,
            )
            return await inspector.inspect_coin(
                raw_symbol=req.symbol,
                timeframe=req.timeframe,
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("خطأ أثناء فحص العملة %s: %s", req.symbol, exc)
        raise HTTPException(status_code=400, detail=f"تعذر فحص العملة: {exc}") from exc


@app.post("/scanner/run")
async def run_market_scan(req: ScanRequest) -> dict[str, Any]:
    db = SignalDatabase()
    notifier = TelegramNotifier()
    predictor = get_cached_predictor(req.timeframe)

    async with BinanceDataClient(use_auth=False) as client:
        scanner = SpotMarketScanner(
            client=client,
            predictor=predictor,
            min_ai_confidence=req.min_ai_confidence,
        )
        signals = await scanner.scan_market(timeframe=req.timeframe, top_n=req.top_n)

        formatted_signals: list[dict[str, Any]] = []
        for sig in signals:
            is_new = False
            if not db.is_signal_already_sent(sig):
                is_new = db.save_signal(sig)
                if is_new and req.notify_telegram:
                    await notifier.send_spot_signal(sig)

            formatted_signals.append(
                {
                    "symbol": sig.symbol,
                    "timeframe": sig.timeframe,
                    "candle_time": sig.candle_time.isoformat(),
                    "entry_price": sig.entry_price,
                    "stop_loss": sig.stop_loss,
                    "take_profit_1": sig.take_profit_1,
                    "take_profit_2": sig.take_profit_2,
                    "risk_pct": round(sig.risk_pct, 2),
                    "reward_pct": round(sig.reward_pct, 2),
                    "rsi_14": round(sig.rsi_14, 2),
                    "volume_ratio": round(sig.volume_ratio, 2),
                    "ai_confidence_pct": sig.ai_confidence_pct,
                    "reasons": sig.reasons,
                    "is_new": is_new,
                }
            )

        return {
            "timeframe": req.timeframe,
            "ai_model_loaded": predictor.is_ready,
            "applied_threshold_pct": scanner.min_ai_confidence,
            "signals_found": len(formatted_signals),
            "signals": formatted_signals,
        }


@app.get("/testnet/trades")
async def get_testnet_trades(limit: int = 50) -> dict[str, Any]:
    ledger = TradeLedger()
    return ledger.get_summary(limit=limit)


@app.post("/testnet/execute-buy")
async def execute_testnet_buy(req: ExecuteOrderRequest) -> dict[str, Any]:
    if not req.confirmed:
        raise HTTPException(
            status_code=400,
            detail="تم رفض الطلب: يجب إرسال confirmed=true لتأكيد تنفيذ الصفقة.",
        )

    symbol = req.symbol.upper().strip()
    try:
        async with SpotTestnetExecutor() as executor:
            available = await executor.get_usdt_balance()
            if available < req.usdt_amount:
                raise HTTPException(
                    status_code=400,
                    detail=f"الرصيد غير كافٍ (المتاح: {available:.2f} USDT).",
                )

            result = await executor.execute_market_buy(
                symbol=symbol,
                usdt_amount=req.usdt_amount,
                confirmed=req.confirmed,
            )
            TradeLedger().record_buy(
                order_id=str(result["order_id"]),
                symbol=symbol,
                quantity=float(result["filled_qty"]),
                price=float(result["avg_price"]),
                spent_usdt=float(result["cost_usdt"]),
            )
            return result
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("خطأ أثناء تنفيذ أمر الشراء عبر API: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/testnet/execute-sell")
async def execute_testnet_sell(req: SellOrderRequest) -> dict[str, Any]:
    if not req.confirmed:
        raise HTTPException(
            status_code=400,
            detail="تم رفض الطلب: يجب إرسال confirmed=true لتأكيد تنفيذ أمر البيع.",
        )

    symbol = req.symbol.upper().strip()
    try:
        async with SpotTestnetExecutor() as executor:
            result = await executor.execute_market_sell(
                symbol=symbol,
                quantity=req.quantity,
                confirmed=req.confirmed,
            )
            pnl_info = TradeLedger().record_sell(
                order_id=str(result["order_id"]),
                symbol=symbol,
                quantity=float(result["filled_qty"]),
                price=float(result["avg_price"]),
                received_usdt=float(result["received_usdt"]),
            )
            result.update(pnl_info)
            return result
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("خطأ أثناء تنفيذ أمر البيع عبر API: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc