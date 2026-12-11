from pydantic import BaseModel, ConfigDict, field_validator
from strategy.parameters import normalize_symbol


class SpotRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    symbol: str

    @field_validator('symbol')
    @classmethod
    def spot_symbol(cls, value):
        return normalize_symbol(value)
