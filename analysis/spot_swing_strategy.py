"""Isolated research strategy. Scores describe conditions, never probabilities."""
import math
import pandas as pd
from analysis.indicators import add_technical_indicators
from analysis.swing_indicators import money_flow_index, anchored_vwap

EMA_PERIOD = int(2e2)
TRIGGER_BARS = 3
EMA_COLUMN = "ema_" + str(EMA_PERIOD)


def closed(frame, duration, now):
    data = frame.copy()
    data.index = pd.to_datetime(data.index, utc=True)
    if not data.index.is_unique or not data.index.is_monotonic_increasing:
        raise ValueError('History must have unique increasing UTC timestamps.')
    data = data.loc[data.index + pd.Timedelta(duration) <= now]
    values = data[['open', 'high', 'low', 'close', 'volume']]
    if not values.map(math.isfinite).all().all() or (values.volume < 0).any():
        raise ValueError('History contains invalid values.')
    if (values[['open','high','low','close']] <= 0).any().any():
        raise ValueError('Prices must be positive.')
    if ((values.low > values[['open','close']].min(axis=1)).any()
            or (values.high < values[['open','close']].max(axis=1)).any()):
        raise ValueError('Invalid OHLC bounds.')
    return data


def position_plan(entry, atr, capital, risk_fraction=.01, fee=1e-3, slippage_bps=5., cap_fraction=.25):
    values = (entry, atr, capital, risk_fraction, fee, slippage_bps, cap_fraction)
    if not all(math.isfinite(v) for v in values):
        raise ValueError('Sizing values must be finite.')
    if min(entry, atr, capital) <= 0 or not 0 < risk_fraction <= .05 or not 0 < cap_fraction <= 1:
        raise ValueError('Invalid risk budget.')
    if not 0 <= fee < .1 or not 0 <= slippage_bps <= 50:
        raise ValueError('Invalid execution cost.')
    cost = entry * (2 * fee + 2 * slippage_bps / float(1e4))
    stop_distance = 2 * atr
    if entry <= stop_distance or 3 * atr <= cost:
        return None
    quantity = min(capital * risk_fraction / (stop_distance + cost), capital * cap_fraction / (entry * (1 + fee)))
    return dict(entry=entry, stop=entry-stop_distance, target_one=entry+3*atr,
                target_two=entry+5*atr, quantity=quantity, risk_budget=capital*risk_fraction,
                estimated_roundtrip_cost_per_unit=cost)


def evaluate(four_hour, daily, as_of, capital=1050., risk_fraction=.01):
    now = pd.Timestamp(as_of)
    if now.tzinfo is None:
        raise ValueError('as_of must identify a timezone.')
    now = now.tz_convert('UTC')
    h = closed(four_hour, '4h', now)
    d = closed(daily, '1d', now)
    provenance = dict(as_of=now.isoformat(), available_at=now.isoformat(),
                      entry_closed_at=(h.index[-1]+pd.Timedelta('4h')).isoformat() if len(h) else None,
                      daily_closed_at=(d.index[-1]+pd.Timedelta('1d')).isoformat() if len(d) else None,
                      weekly_anchor='Monday midnight UTC; volume weighted 4h typical prices',
                      monthly_anchor='First day midnight UTC; volume weighted daily typical prices',
                      trigger_window_bars=TRIGGER_BARS, daily_cross_is_required=False,
                      daily_ema_period=EMA_PERIOD, daily_slope_lookback_bars=5,
                      mfi_period=14, mfi_rebound_level=25, mfi_rising_level=50,
                      rsi_reclaim_level=35, volume_reference='previous twenty closed bars')
    def result(groups, reasons, plan=None, cross=None):
        return dict(strategy='spot_swing_research_v1', action='BUY' if groups and all(groups.values()) else 'WAIT',
                    condition_score=round(sum(groups.values()) / len(groups) * (50+50), 2) if groups else 0.,
                    groups=groups, reasons=reasons, plan=plan, daily_cross_event=cross, provenance=provenance)
    if len(h) < EMA_PERIOD or len(d) < EMA_PERIOD + 5:
        return result({}, ['insufficient_history'])
    if (now - (h.index[-1]+pd.Timedelta('4h')) >= pd.Timedelta('4h')
            or now - (d.index[-1]+pd.Timedelta('1d')) >= pd.Timedelta('1d')):
        return result({}, ['stale_history'])
    if (h.index.to_series().diff().dropna() != pd.Timedelta('4h')).any() or (d.index.to_series().diff().dropna() != pd.Timedelta('1d')).any():
        return result({}, ['discontinuous_history'])
    h = add_technical_indicators(h)
    d = add_technical_indicators(d)
    mfi = money_flow_index(h)
    weekly, monthly = anchored_vwap(h, 'week'), anchored_vwap(d, 'month')
    regime = bool(d.close.iloc[-1] > d[EMA_COLUMN].iloc[-1] and d[EMA_COLUMN].iloc[-1] > d[EMA_COLUMN].iloc[-6])
    cross = bool(d.close.iloc[-2] <= d[EMA_COLUMN].iloc[-2] and d.close.iloc[-1] > d[EMA_COLUMN].iloc[-1])
    flow = bool((mfi.iloc[-2] <= 25 < mfi.iloc[-1]) or (mfi.iloc[-1] > 50 and mfi.iloc[-1] > mfi.iloc[-2]))
    volume = bool(h.volume.iloc[-1] > h.volume.shift(1).rolling(20).mean().iloc[-1])
    macd_cross = (h.macd > h.macd_signal) & (h.macd.shift(1) <= h.macd_signal.shift(1))
    rsi_cross = (h.rsi_14 > 35) & (h.rsi_14.shift(1) <= 35)
    trigger = bool((macd_cross | rsi_cross).iloc[-TRIGGER_BARS:].any())
    vwap = bool(h.close.iloc[-1] > weekly.iloc[-1] and d.close.iloc[-1] > monthly.iloc[-1])
    plan = position_plan(float(h.close.iloc[-1]), float(h.atr_14.iloc[-1]), capital, risk_fraction)
    groups = dict(daily_trend=regime, money_flow_and_volume=flow and volume, anchored_vwap=vwap, recent_trigger=trigger, risk_cost_guard=plan is not None)
    reasons = [name + '_not_met' for name, passed in groups.items() if not passed]
    if not flow:
        reasons.append('mfi_rebound_or_rise_not_met')
    if not volume:
        reasons.append('volume_not_above_previous_twenty_mean')
    return result(groups, reasons, plan, cross)
