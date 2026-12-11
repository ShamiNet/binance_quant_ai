"""Paired chronological signal comparison using the existing execution simulator."""
import inspect
import hashlib
import pandas as pd
from analysis.indicators import add_technical_indicators
from analysis.spot_swing_strategy import evaluate, closed
from backtest.simulation import simulate
from backtest.metrics import equity_metrics, profit_factor


def _technical_signals(frame):
    previous = frame.shift(1)
    return ((frame.close > frame.ema_50) & (frame.ema_20 > frame.ema_50)
            & frame.rsi_14.between(45., 68.) & (frame.macd_hist > 0)
            & (frame.macd_hist > previous.macd_hist) & (frame.volume_ratio >= 1.05))


def compare(four_hour, daily, start, end, symbol='BTC/USDT', initial=1050., amount=250., fee=1e-3, slippage_bps=5., target_atr=3.):
    """Fixed window, shared fixed notional/costs/ATR exits; no fitting or selection."""
    from backtest.engine import SpotBacktestEngine
    SpotBacktestEngine(initial, amount, fee, slippage_bps)
    if target_atr not in (3., 5.):
        raise ValueError('Predeclare target ATR as three or five.')
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start.tzinfo is None or end.tzinfo is None or start >= end:
        raise ValueError('A fixed increasing timezone-aware window is required.')
    h = closed(four_hour, '4h', end)
    d = closed(daily, '1d', end)
    if len(h.loc[h.index < start]) < int(2e2) or len(d.loc[d.index + pd.Timedelta('1d') <= start]) < int(2e2)+5:
        raise ValueError('Need warmup before evaluation start, including daily EMA history.')
    h = add_technical_indicators(h)
    evaluation = h.loc[(h.index >= start) & (h.index + pd.Timedelta('4h') <= end)]
    if evaluation.empty or evaluation.index[0] != start or evaluation.index[-1]+pd.Timedelta('4h') != end:
        raise ValueError('Window must align to available full four-hour bars.')
    if (h.index.to_series().diff().dropna() != pd.Timedelta('4h')).any():
        raise ValueError('Discontinuous four-hour history.')
    prefix = h.loc[h.index < start].tail(int(2e2))
    frame = pd.concat([prefix, evaluation]).copy()
    frame.attrs['symbol'] = symbol
    technical = _technical_signals(frame)
    swing = pd.Series(False, index=frame.index)
    # Signals belong to the closed bar and execute on the next bar open.
    for stamp in frame.index[int(2e2)-1:-1]:
        decision = evaluate(h.loc[:stamp], d, stamp+pd.Timedelta('4h'), initial)
        swing.loc[stamp] = decision['action'] == 'BUY'
    reports = {}
    for name, signals in [('current_technical_only', technical), ('modified_spot_research', swing)]:
        execution = frame.copy()
        # Feed the exact existing simulator. Encode only the signal gate; retain real OHLC/ATR.
        execution['ema_50'] = 0.
        execution['ema_20'] = 1.
        execution['rsi_14'] = 50.
        execution['macd_hist'] = range(1, len(frame)+1)
        execution['volume_ratio'] = signals.astype(float)*2
        capital, trades, curve = simulate(execution, initial, amount, fee, slippage_bps, 2., target_atr, None, 42.)
        drawdown, sharpe = equity_metrics(curve, '4h')
        wins = sum(t.pnl_usdt > 0 for t in trades)
        reports[name] = dict(final_capital=capital, return_pct=(capital/initial-1)*(50+50),
                             trade_count=len(trades), wins=wins,
                             win_rate_pct=wins/len(trades)*(50+50) if trades else None,
                             max_drawdown_pct=drawdown, sharpe_ratio=sharpe,
                             profit_factor=profit_factor(trades), signal_count=int(signals.iloc[int(2e2)-1:-1].sum()))
    return dict(symbol=symbol, start=start.isoformat(), end=end.isoformat(), bars=len(evaluation), reports=reports,
                methodology=dict(sizing='identical fixed quote notional; isolated strategy risk sizing is not compared',
                                 initial=initial, amount=amount, fee_rate=fee, slippage_bps=slippage_bps,
                                 stop_atr=2., target_atr=target_atr, entry='next open after closed signal',
                                 simulator_sha256=hashlib.sha256(inspect.getsource(simulate).encode()).hexdigest(),
                                 entry_history_sha256=hashlib.sha256(h.to_csv().encode()).hexdigest(),
                                 daily_history_sha256=hashlib.sha256(d.to_csv().encode()).hexdigest(),
                                 entry_history_start=h.index[0].isoformat(), daily_history_start=d.index[0].isoformat(),
                                 daily_history_bars=len(d), entry_history_bars=len(h),
                                 selection='fixed chronological window; no optimization'),
                limitations=['Technical-only baseline; production AI model is not evaluated.',
                             'Identical fixed notional isolates entries; risk-budget sizing is reported by standalone analysis only.',
                             'No partial target exits; target is predeclared as three or five ATR.',
                             'OHLC intrabar ambiguity is resolved stop-first by existing simulator.',
                             'Historical result does not establish future returns; no orders are placed.'])
