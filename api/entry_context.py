"""Client-presented evidence is retained without claiming server verification."""
from datetime import datetime
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field
from api.request_types import SpotRequest


class EntryContext(SpotRequest):
    model_config = ConfigDict(allow_inf_nan=False, extra='forbid')
    schema_version: Literal[1] = 1
    timeframe: str = Field(min_length=1, max_length=16)
    final_signal: str | None = Field(default=None, max_length=32)
    advisory_action: str | None = Field(default=None, max_length=32)
    advisory_confidence_pct: float | None = Field(default=None, ge=0, le=1e2)
    recommendation_action: str | None = Field(default=None, max_length=32)
    recommendation_headline: str | None = Field(default=None, max_length=2048)
    ai_confidence_pct: float | None = Field(default=None, ge=0, le=1e2)
    applied_threshold_pct: float | None = Field(default=None, ge=0, le=1e2)
    mtf_confirmation: dict[str, Any] | None = None
    reference_entry: float | None = Field(default=None, gt=0)
    stop_loss: float | None = Field(default=None, gt=0)
    take_profit_1: float | None = Field(default=None, gt=0)
    take_profit_2: float | None = Field(default=None, gt=0)
    decision_at: datetime | None = None
    response_at: datetime | None = None
    advisory_updated_at: datetime | None = None
    source: str | None = Field(default=None, max_length=128)
