"""Long-only event sequencing: open entry, intrabar protection, close valuation."""
import math
from backtest.metrics import BPS, PERCENT


def simulate(frame, initial, amount, fee, slippage_bps, sl_mult, tp_mult, probabilities, threshold):
    cash, position = initial, None
    trades, curve = [], []
    warmup = int(2e2)
    slip = slippage_bps / BPS
    curve.append({'time': frame.index[warmup - 1].isoformat(), 'equity': initial})

    def close(price, stamp, reason):
        nonlocal cash, position
        from backtest.engine import TradeRecord
        fill = price * (1. - slip)
        proceeds = position['qty'] * fill * (1. - fee)
        pnl = proceeds - amount
        cash += proceeds
        trades.append(TradeRecord(position['symbol'], position['time'], stamp,
                                  position['entry'], fill, reason, pnl, pnl / amount * PERCENT))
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
        if not had_position and cash >= amount and signal:
            entry = float(bar['open']) * (1. + slip)
            stop = entry - sl_mult * atr
            if stop > 0:
                cash -= amount
                position = dict(symbol=frame.attrs['symbol'], time=stamp, entry=entry,
                                qty=amount * (1. - fee) / entry, stop=stop,
                                target=entry + tp_mult * atr)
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
