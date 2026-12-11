from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any


@dataclass(frozen=True)
class TradeRecord:
    symbol: str
    entry_time: datetime
    exit_time: datetime
    entry_price: float
    exit_price: float
    exit_reason: str
    pnl_usdt: float
    pnl_pct: float


@dataclass(frozen=True)
class BacktestReport:
    symbol: str
    timeframe: str
    candles_count: int
    initial_capital: float
    final_capital: float
    net_profit_usdt: float
    net_profit_pct: float
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate_pct: float
    max_drawdown_pct: float
    sharpe_ratio: float
    profit_factor: float
    equity_curve: list[dict[str, Any]]
    trades: list[TradeRecord]

