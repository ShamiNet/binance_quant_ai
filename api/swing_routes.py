"""Read-only research analysis; never submits or approves an order."""
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import Field
from api.request_types import SpotRequest
from backtest.worker import run_cpu
from data.binance_client import BinanceDataClient

router = APIRouter(prefix='/analysis', tags=['Spot research'])


class SwingRequest(SpotRequest):
    capital: float = Field(default=1050., gt=0)
    risk_fraction: float = Field(default=.01, gt=0, le=.02)


@router.post('/spot-swing')
async def analyze_swing(request: SwingRequest):
    from analysis.spot_swing_strategy import evaluate
    try:
        async with BinanceDataClient(use_auth=False) as client:
            four_hour = await client.fetch_extended_ohlcv(
                symbol=request.symbol, timeframe='4h', total_candles=555)
            daily = await client.fetch_extended_ohlcv(
                symbol=request.symbol, timeframe='1d', total_candles=555)
        result = await run_cpu(evaluate, four_hour=four_hour, daily=daily,
                               as_of=pd.Timestamp.now(tz='UTC'), capital=request.capital,
                               risk_fraction=request.risk_fraction)
        return {'symbol': request.symbol, 'mode': 'SPOT_RESEARCH',
                'production_strategy_changed': False, **result}
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
