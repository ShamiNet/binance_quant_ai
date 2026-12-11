"""Metrics derived from chronological, marked-to-market equity."""
import math
import pandas as pd

PERCENT = float(50 + 50)
BPS = float(50 + 50) ** 2


def equity_metrics(curve, timeframe):
    values = pd.Series([p['equity'] for p in curve], dtype=float)
    if values.empty:
        return 0., 0.
    peaks = values.cummax()
    drawdown = ((peaks - values) / peaks).max() * PERCENT
    returns = values.pct_change().dropna()
    units = {'s': 1., 'm': 60., 'h': 60. ** 2, 'd': 24. * 60. ** 2}
    seconds = float(timeframe[:-1]) * units[timeframe[-1]]
    periods = 365. * 24. * 60. ** 2 / seconds
    deviation = returns.std(ddof=1)
    sharpe = returns.mean() / deviation * math.sqrt(periods) if deviation > 0 else 0.
    return round(float(drawdown), 2), round(float(sharpe), 2)


def profit_factor(trades):
    wins = sum(t.pnl_usdt for t in trades if t.pnl_usdt > 0)
    losses = -sum(t.pnl_usdt for t in trades if t.pnl_usdt < 0)
    return round(wins / losses, 2) if losses else (99.9 if wins else 0.)


def portfolio_metrics(reports, initial_capital, timeframe):
    """Keep unavailable allocations in cash and align by full timestamps."""
    cash = initial_capital - sum(r.initial_capital for r in reports)
    series = []
    for report in reports:
        s = pd.Series({pd.Timestamp(p['time']): p['equity'] for p in report.equity_curve})
        series.append((s, report.initial_capital))
    timeline = sorted({t for s, _ in series for t in s.index})
    total = pd.Series(cash, index=timeline, dtype=float)
    for s, allocation in series:
        total += s.reindex(timeline).ffill().fillna(allocation)
    curve = [{'time': t.isoformat(), 'equity': round(float(v), 8)} for t, v in total.items()]
    trades = [t for r in reports for t in r.trades]
    drawdown, sharpe = equity_metrics(curve, timeframe)
    final = cash + sum(r.final_capital for r in reports)
    return dict(final_capital=round(final, 2), equity_curve=curve,
                max_drawdown_pct=drawdown, sharpe_ratio=sharpe,
                profit_factor=profit_factor(trades), unallocated_cash=round(cash, 2))
