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
    return round(wins / losses, 2) if losses else None


def performance_summary(trades, curve=None, timeframe=None):
    """Descriptive cost-accounted statistics; no fabricated ratio without a denominator."""
    def field(trade, key, default=0.):
        value = trade.get(key, default) if isinstance(trade, dict) else getattr(trade, key, default)
        value = float(value)
        if not math.isfinite(value):
            raise ValueError('Non-finite performance evidence')
        return value
    pnls = [field(t, 'pnl' if isinstance(t, dict) else 'pnl_usdt') for t in trades]
    wins = [v for v in pnls if v > 0]
    losses = [-v for v in pnls if v < 0]
    n = len(pnls)
    fees = sum(field(t, 'total_fees') for t in trades)
    slippage = sum(field(t, 'total_slippage_cost') for t in trades)
    if fees < 0 or slippage < 0:
        raise ValueError('Invalid performance costs')
    sortino = drawdown = sharpe = None
    if curve and timeframe:
        values = pd.Series([point['equity'] for point in curve], dtype=float)
        if not values.map(math.isfinite).all() or (values <= 0).any():
            raise ValueError('Invalid equity curve')
        drawdown, _ = equity_metrics(curve, timeframe)
        returns = values.pct_change().dropna()
        seconds = float(pd.Timedelta(timeframe.replace('m', 'min')).total_seconds())
        annual = math.sqrt(365*24*3600/seconds)
        if len(returns) >= 2:
            std = float(returns.std(ddof=1))
            downside = math.sqrt(float(returns.clip(upper=0).pow(2).mean()))
            sharpe = float(returns.mean())/std*annual if std > 0 else None
            sortino = float(returns.mean())/downside*annual if downside > 0 else None
    ratios = [p/field(t, 'risk' if isinstance(t, dict) else 'planned_risk')
              for t,p in zip(trades,pnls) if field(t, 'risk' if isinstance(t, dict) else 'planned_risk') > 0]
    return dict(total_trades=n, wins=len(wins), losses=len(losses), flat_trades=n-len(wins)-len(losses),
                win_rate_pct=len(wins)/n*100 if n else None, net_profit_usdt=sum(pnls),
                profit_factor=sum(wins)/sum(losses) if losses else None,
                profit_factor_status='measured' if losses else 'no_closed_trades' if not n else 'no_losses',
                expectancy_usdt=sum(pnls)/n if n else None,
                average_win_loss_ratio=(sum(wins)/len(wins))/(sum(losses)/len(losses)) if wins and losses else None,
                realized_r_multiple=sum(ratios)/len(ratios) if ratios else None,
                total_fees=fees, total_slippage_cost=slippage, sortino_ratio=sortino,
                sharpe_ratio=sharpe, max_drawdown_pct=drawdown,
                equity_history_available=bool(curve), minimum_descriptive_trades=30,
                sample_status='limited_sample' if n<30 else 'descriptive_only',
                warning='Descriptive sample, not proof of profitability. Undefined denominators remain null.')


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
                profit_factor=profit_factor(trades), unallocated_cash=round(cash, 2),
                performance_summary=performance_summary(trades, curve, timeframe))
