from fastapi import APIRouter, HTTPException
from pydantic import Field, field_validator
from api.backtest_routes import PortfolioBacktestRequest
from backtest.history import closed_history
from backtest.walk_forward import run_walk_forward
from backtest.walk_forward_plan import WalkForwardSpec
from backtest.worker import run_cpu
from data.binance_client import BinanceDataClient
from strategy.parameters import normalize_symbol

router = APIRouter(prefix='/backtest', tags=['Walk-Forward'])


class WalkForwardRequest(PortfolioBacktestRequest):
    symbol: str = 'BTC/USDT'
    candles: int = Field(default=1555, ge=999, le=5555)
    train_bars: int = Field(default=555, ge=425, le=2555)
    validation_bars: int = Field(default=125, ge=55, le=555)
    test_bars: int = Field(default=125, ge=55, le=555)
    embargo: int = Field(default=24, ge=1, le=125)
    horizon: int = Field(default=12, ge=1, le=55)
    max_folds: int = Field(default=5, ge=2, le=8)

    @field_validator('symbol')
    @classmethod
    def spot_symbol(cls, value):
        return normalize_symbol(value)


@router.post('/walk-forward')
async def walk_forward(req: WalkForwardRequest):
    try:
        spec = WalkForwardSpec(**req.model_dump(include=set(WalkForwardSpec.__dataclass_fields__)))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    async with BinanceDataClient(use_auth=False) as client:
        df = closed_history(await client.fetch_extended_ohlcv(
            symbol=req.symbol, timeframe=req.timeframe, total_candles=req.candles), req.timeframe)
        btc = df if req.symbol == 'BTC/USDT' else closed_history(await client.fetch_extended_ohlcv(
            symbol='BTC/USDT', timeframe=req.timeframe, total_candles=req.candles), req.timeframe)
    try:
        return await run_cpu(run_walk_forward, df=df, btc_df=btc, symbol=req.symbol,
                             timeframe=req.timeframe, spec=spec)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
