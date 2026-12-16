from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, ConfigDict

from ai.predictor import SpotAIPredictor
from backtest.engine import SpotBacktestEngine
from backtest.metrics import BPS
from backtest.simulation import ALLOCATION, RISK, DAILY_LOSS, MAX_DRIFT
from execution.costs import FEE, SLIPPAGE
from backtest.metrics import portfolio_metrics
from backtest.history import closed_history, TIMEFRAMES
from backtest.worker import run_cpu
from pydantic import field_validator
from strategy.parameters import normalize_symbol
from core.logger import get_logger
from data.binance_client import BinanceDataClient

logger = get_logger("api.backtest_routes")
router = APIRouter(prefix="/backtest", tags=["Backtest"])

_BT_PREDICTOR_CACHE: Dict[str, tuple[float, SpotAIPredictor]] = {}


def _get_predictor(timeframe: str) -> SpotAIPredictor:
    tf = "1m" if timeframe in {"1s", "5s", "15s", "30s"} else timeframe
    model_path = Path(f"models/spot_lgbm_{tf}.joblib")
    mtime = model_path.stat().st_mtime if model_path.exists() else -1.0
    cached = _BT_PREDICTOR_CACHE.get(tf)
    if cached and cached[0] == mtime:
        return cached[1]
    pred = SpotAIPredictor(timeframe=tf)
    _BT_PREDICTOR_CACHE[tf] = (mtime, pred)
    return pred


class PortfolioBacktestRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    symbols: List[str] = Field(default=["BTC/USDT", "ETH/USDT", "SOL/USDT"])
    timeframe: str = Field(default="1h")
    candles: int = Field(default=999, ge=300, le=3555)
    initial_capital: float = Field(default=1000.0, gt=50.0)
    trade_amount_usdt: float = Field(default=200.0, gt=10.0)
    use_ai_filter: bool = Field(default=True)
    min_ai_confidence: Optional[float] = Field(default=None, ge=0., le=float(50 + 50))
    sl_mult: float = Field(default=1.4, gt=0.2, le=10.0)
    tp_mult: float = Field(default=2.2, gt=0.5, le=20.0)


    slippage_bps: float = Field(default=SLIPPAGE * BPS, ge=0., le=50., allow_inf_nan=False)

    @field_validator('symbols')
    @classmethod
    def spot_symbols(cls, values):
        normalized = list(dict.fromkeys(normalize_symbol(value) for value in values))
        if not 1 <= len(normalized) <= 8:
            raise ValueError('Provide between one and eight unique Spot symbols.')
        return normalized

    @field_validator('timeframe')
    @classmethod
    def supported_timeframe(cls, value):
        if value not in TIMEFRAMES:
            raise ValueError('Unsupported timeframe.')
        return value


@router.post("/portfolio")
async def run_portfolio_backtest(req: PortfolioBacktestRequest) -> Dict[str, Any]:
    """تشغيل اختبار رجعي شامل للمحفظة مع حساب Equity Curve و Sharpe Ratio و Max Drawdown."""
    clean_symbols = list(dict.fromkeys([
        s.upper().strip() if "/" in s else f"{s.upper().strip()}/USDT"
        for s in req.symbols
        if s.strip()
    ]))
    if not clean_symbols:
        raise HTTPException(status_code=400, detail="يجب تحديد عملة واحدة على الأقل للاختبار.")

    if len(clean_symbols) > 8:
        raise HTTPException(status_code=422, detail="At most eight unique symbols are supported.")
    predictor = await run_cpu(_get_predictor, timeframe=req.timeframe) if req.use_ai_filter else None
    if predictor is not None and not predictor.is_ready:
        raise HTTPException(status_code=409, detail="Requested AI model is unavailable.")
    per_coin_capital = req.initial_capital / len(clean_symbols)
    per_coin_trade = min(req.trade_amount_usdt, per_coin_capital)

    engine = SpotBacktestEngine(
        initial_capital=per_coin_capital,
        trade_amount_usdt=per_coin_trade,
        slippage_bps=req.slippage_bps,
    )

    reports = []
    skipped_symbols = []
    async with BinanceDataClient(use_auth=False) as client:
        btc_df = await client.fetch_extended_ohlcv(symbol="BTC/USDT", timeframe=req.timeframe, total_candles=req.candles)
        for sym in clean_symbols:
            try:
                df = await client.fetch_extended_ohlcv(
                    symbol=sym,
                    timeframe=req.timeframe,
                    total_candles=req.candles,
                )
                rep = await run_cpu(engine.run,
                    symbol=sym,
                    timeframe=req.timeframe,
                    df=closed_history(df, req.timeframe),
                    btc_df=btc_df,
                    predictor=predictor,
                    min_ai_confidence=req.min_ai_confidence,
                    sl_mult=req.sl_mult,
                    tp_mult=req.tp_mult,
                )
                reports.append(rep)
                await asyncio.sleep(0.1)
            except Exception as exc:
                skipped_symbols.append(sym)
                logger.warning("تخطي %s في الاختبار الرجعي: %s", sym, exc)

    if not reports:
        raise HTTPException(status_code=500, detail="تعذر جلب بيانات كافية لتنفيذ الاختبار الرجعي.")

    metrics = portfolio_metrics(reports, req.initial_capital, req.timeframe)
    total_final = metrics['final_capital']
    net_profit = total_final - req.initial_capital
    total_trades = sum(r.total_trades for r in reports)
    total_wins = sum(r.winning_trades for r in reports)
    win_rate = total_wins / total_trades * float(50 + 50) if total_trades else 0.

    # تجميع منحنى رأس المال الموحد للمحفظة
    combined_curve = metrics['equity_curve']
    max_dd, avg_sharpe, avg_pf = (metrics[k] for k in
                                 ('max_drawdown_pct', 'sharpe_ratio', 'profit_factor'))

    per_symbol_summary = [
        {
            "symbol": r.symbol,
            "net_profit_usdt": r.net_profit_usdt,
            "net_profit_pct": r.net_profit_pct,
            "total_trades": r.total_trades,
            "win_rate_pct": r.win_rate_pct,
            "max_drawdown_pct": r.max_drawdown_pct,
            "sharpe_ratio": r.sharpe_ratio,
        }
        for r in reports
    ]

    recent_trades = [
        {
            "symbol": t.symbol,
            "entry_time": t.entry_time.strftime("%Y-%m-%d %H:%M"),
            "exit_time": t.exit_time.strftime("%Y-%m-%d %H:%M"),
            "entry_price": round(t.entry_price, 6),
            "exit_price": round(t.exit_price, 6),
            "exit_reason": t.exit_reason,
            "pnl_usdt": round(t.pnl_usdt, 2),
            "pnl_pct": round(t.pnl_pct, 2),
            "quantity": t.quantity,
            "cost": t.cost,
            "total_fees": t.total_fees,
            "total_slippage_cost": t.total_slippage_cost,
            "planned_risk": t.planned_risk,
        }
        for r in reports
        for t in r.trades[-15:]
    ]

    return {
        "timeframe": req.timeframe,
        "candles_per_symbol": req.candles,
        "use_ai_filter": req.use_ai_filter,
        "initial_capital": round(req.initial_capital, 2),
        "final_capital": round(total_final, 2),
        "net_profit_usdt": round(net_profit, 2),
        "net_profit_pct": round((net_profit / req.initial_capital) * 100.0, 2),
        "total_trades": total_trades,
        "winning_trades": total_wins,
        "win_rate_pct": round(win_rate, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "sharpe_ratio": round(avg_sharpe, 2),
        "profit_factor": round(avg_pf, 2) if avg_pf is not None else None,
        "performance_summary": metrics['performance_summary'],
        "equity_curve": combined_curve,
        "per_symbol": per_symbol_summary,
        "recent_trades": sorted(recent_trades, key=lambda t: t["exit_time"], reverse=True)[:30],
        "unallocated_cash": metrics["unallocated_cash"],
        "skipped_symbols": skipped_symbols,
        "metric_basis": "annualized_bar_equity",
        "slippage_bps": req.slippage_bps,
        "execution_model": "ohlc_next_open_stop_first",
        "fee_rate_per_side": FEE,
        "total_fees": sum(t.total_fees for r in reports for t in r.trades),
        "total_slippage_cost": sum(t.total_slippage_cost for r in reports for t in r.trades),
        "per_symbol_limits": dict(max_allocation_fraction=ALLOCATION, risk_fraction=RISK,
                                  daily_loss_fraction=DAILY_LOSS, entry_drift_fraction=MAX_DRIFT),
        "execution_warning": "Independent symbol budgets. OHLC cannot verify spread, depth, exchange filters or live advisory checks. Gaps can exceed planned risk.",
        "validation_warning": "AI training provenance is not verified; optimization is in-sample.",
    }

class OptimizeRequest(PortfolioBacktestRequest):
    symbol: str = Field(default="SOL/USDT")
    timeframe: str = Field(default="1h")
    candles: int = Field(default=1555, ge=350, le=3555)
    initial_capital: float = Field(default=1050.0, gt=50.0)
    trade_amount_usdt: float = Field(default=250.0, gt=10.0)

    @field_validator('symbol')
    @classmethod
    def spot_symbol(cls, value):
        return normalize_symbol(value)


@router.post("/optimize")
async def optimize_symbol_strategy(req: OptimizeRequest) -> Dict[str, Any]:
    """البحث الشبكي الذكي لإيجاد أفضل عتبة AI ومضاعفات SL و TP لكل عملة."""
    sym = req.symbol.upper().strip() if "/" in req.symbol else f"{req.symbol.upper().strip()}/USDT"
    predictor = await run_cpu(_get_predictor, timeframe=req.timeframe)
    if not predictor.is_ready:
        raise HTTPException(status_code=409, detail="Optimization requires a ready AI model.")
    engine = SpotBacktestEngine(
        initial_capital=req.initial_capital,
        trade_amount_usdt=min(req.trade_amount_usdt, req.initial_capital),
        slippage_bps=req.slippage_bps,
    )

    async with BinanceDataClient(use_auth=False) as client:
        btc_df = await client.fetch_extended_ohlcv(symbol="BTC/USDT", timeframe=req.timeframe, total_candles=req.candles)
        df = await client.fetch_extended_ohlcv(symbol=sym, timeframe=req.timeframe, total_candles=req.candles)

    candidates = []
    for conf in [38.0, 44.0, 50.0, 56.0]:
        for sl_m in [1.3, 1.7, 2.1]:
            for tp_m in [2.2, 2.8, 3.5]:
                rep = await run_cpu(engine.run,
                    symbol=sym,
                    timeframe=req.timeframe,
                    df=closed_history(df, req.timeframe),
                    btc_df=btc_df,
                    predictor=predictor,
                    min_ai_confidence=conf,
                    sl_mult=sl_m,
                    tp_mult=tp_m,
                )
                if rep.total_trades >= 2:
                    candidates.append({
                        "min_ai_confidence": conf,
                        "sl_mult": sl_m,
                        "tp_mult": tp_m,
                        "net_profit_usdt": rep.net_profit_usdt,
                        "net_profit_pct": rep.net_profit_pct,
                        "total_trades": rep.total_trades,
                        "win_rate_pct": rep.win_rate_pct,
                        "max_drawdown_pct": rep.max_drawdown_pct,
                        "sharpe_ratio": rep.sharpe_ratio,
                        "profit_factor": rep.profit_factor,
                    })

    candidates.sort(key=lambda x: (x["sharpe_ratio"], x["net_profit_usdt"]), reverse=True)
    return {
        "symbol": sym,
        "timeframe": req.timeframe,
        "tested_combinations": 36,
        "validation_mode": "in_sample",
        "validation_warning": "Independent out-of-sample validation is required before use.",
        "best_configs": candidates[:5],
    }
