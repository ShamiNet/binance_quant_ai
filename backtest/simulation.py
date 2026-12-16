"""Long-only event sequencing: open entry, intrabar protection, close valuation."""
import math
from backtest.metrics import BPS, PERCENT
from backtest.records import TradeRecord

# Scale the paper wallet's 10 / .25 / .75 USDT caps per 25 USDT sleeve.
ALLOCATION = 10 / 25
RISK = .25 / 25
DAILY_LOSS = .75 / 25
MAX_DRIFT = .003


def plan_entry(reference, opening, atr, sl_mult, tp_mult, fee, slip, budget, risk_limit):
    # Levels are known at signal close. A gap must not silently move protection.
    stop, target = reference - sl_mult * atr, reference + tp_mult * atr
    if not 0 < stop < opening < target or abs(opening / reference - 1) > MAX_DRIFT:
        return None
    entry = opening * (1 + slip)
    unit_cost = entry * (1 + fee)
    unit_risk = unit_cost - stop * (1 - slip) * (1 - fee)
    unit_reward = target * (1 - slip) * (1 - fee) - unit_cost
    if not 0 < unit_risk <= unit_reward or risk_limit <= 0:
        return None
    qty = min(budget / unit_cost, risk_limit / unit_risk)
    return dict(entry=entry, qty=qty, cost=qty * unit_cost, stop=stop, target=target,
                risk=qty * unit_risk, entry_slip=entry - opening)


def simulate(frame, initial, amount, fee, slippage_bps, sl_mult, tp_mult, probabilities, threshold):
    cash, position = initial, None
    trades, curve = [], []
    day, daily_pnl = None, 0.
    warmup = int(2e2)
    slip = slippage_bps / BPS
    curve.append({'time': frame.index[warmup - 1].isoformat(), 'equity': initial})

    def close(price, stamp, reason):
        nonlocal cash, position, daily_pnl
        fill = price * (1. - slip)
        proceeds = position['qty'] * fill * (1. - fee)
        pnl = proceeds - position['cost']
        daily_pnl += pnl
        cash += proceeds
        trades.append(TradeRecord(position['symbol'], position['time'], stamp,
                                  position['entry'], fill, reason, pnl, pnl / position['cost'] * PERCENT,
                                  quantity=position['qty'], cost=position['cost'],
                                  total_fees=position['qty'] * (position['entry'] + fill) * fee,
                                  total_slippage_cost=position['qty'] * (position['entry_slip'] + price - fill),
                                  planned_risk=position['risk']))
        position = None

    for i in range(warmup, len(frame)):
        bar, prev, prev2 = frame.iloc[i], frame.iloc[i - 1], frame.iloc[i - 2]
        stamp = frame.index[i].to_pydatetime()
        had_position = position is not None
        atr = float(prev['atr_14'])
        ai_ok = probabilities is None or float(probabilities[i - 1]) >= threshold
        signal = (ai_ok and math.isfinite(atr) and atr > 0
                  and prev['close'] > prev['ema_50'] and prev['ema_20'] > prev['ema_50']
                  and 45. <= prev['rsi_14'] <= 68. and prev['macd_hist'] > 0
                  and prev['macd_hist'] > prev2['macd_hist'] and prev['volume_ratio'] >= 1.05)
        timestamp = frame.index[i]
        utc_day = (timestamp.tz_convert('UTC') if timestamp.tzinfo else timestamp).date()
        if day != utc_day:
            day, daily_pnl = utc_day, 0.
        if not had_position and cash >= amount and signal:
            basis = min(initial, cash)
            position = plan_entry(float(prev['close']), float(bar['open']), atr, sl_mult, tp_mult,
                                  fee, slip, min(amount, basis * ALLOCATION),
                                  min(basis * RISK, initial * DAILY_LOSS + daily_pnl))
            if position:
                cash -= position['cost']
                position.update(symbol=frame.attrs['symbol'], time=stamp)
        if position is not None:
            opening = float(bar['open'])
            if opening <= position['stop']:
                close(opening, stamp, 'وقف خسارة (SL)')
            elif opening >= position['target']:
                close(position['target'], stamp, 'تحقيق الهدف (TP)')
            elif bar['low'] <= position['stop']:
                close(position['stop'], stamp, 'وقف خسارة (SL)')
            elif bar['high'] >= position['target']:
                close(position['target'], stamp, 'تحقيق الهدف (TP)')
        if i == len(frame) - 1 and position is not None:
            close(float(bar['close']), stamp, 'إغلاق نهاية الفترة')
        floating = position['qty'] * float(bar['close']) * (1. - slip) * (1. - fee) if position else 0.
        curve.append({'time': frame.index[i].isoformat(), 'equity': cash + floating})
    return cash, trades, curve
