import re
from pydantic import BaseModel, ConfigDict, Field, field_validator
from backtest.history import TIMEFRAMES


def normalize_symbol(value: str) -> str:
    value = value.strip().upper()
    if '/' not in value:
        value += '/USDT'
    if not re.fullmatch(r'[A-Z\d]{2,20}/USDT', value):
        raise ValueError('Only Spot base/USDT symbols are supported.')
    return value


class StrategyParams(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True, allow_inf_nan=False)
    symbol: str
    timeframe: str
    min_ai_confidence: float = Field(ge=0., le=float(50 + 50))
    sl_mult: float = Field(gt=0.2, le=10.)
    tp_mult: float = Field(gt=0.5, le=20.)

    @field_validator('symbol')
    @classmethod
    def spot_symbol(cls, value):
        return normalize_symbol(value)

    @field_validator('timeframe')
    @classmethod
    def supported_timeframe(cls, value):
        if value not in TIMEFRAMES:
            raise ValueError('Unsupported timeframe.')
        return value


class StrategyApproval(StrategyParams):
    expected_revision: int = Field(ge=0, strict=True)
