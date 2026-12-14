from datetime import datetime
from typing import Any, Dict, List


def format_duration(seconds: int) -> str:
    secs = max(0, int(seconds))
    days, rem = divmod(secs, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, sec = divmod(rem, 60)
    if days > 0:
        return f"{days}ي {hours}س {minutes}د"
    if hours > 0:
        return f"{hours}س {minutes}د"
    if minutes > 0:
        return f"{minutes}د {sec}ث"
    return f"{sec}ث"


def enrich_guard_position(pos: Dict[str, Any]) -> Dict[str, Any]:
    """حساب جميع المؤشرات المالية والكمية المشتقة للصفقة المراقبة."""
    enriched = dict(pos)
    qty = float(enriched.get("quantity") or 0.0)
    entry = float(enriched.get("entry_price") or 0.0)
    last = float(enriched.get("last_price") or entry)
    sl = float(enriched.get("stop_loss") or 0.0)
    init_sl = float(enriched.get("initial_stop_loss") or sl)
    tp1 = float(enriched.get("take_profit_1") or 0.0)
    tp2 = float(enriched.get("take_profit_2") or 0.0)
    highest = max(float(enriched.get("highest_price") or entry), last, entry)
    lowest = min(float(enriched.get("lowest_price") or entry), last, entry)

    entry_val = qty * entry
    current_val = qty * last
    pnl_usdt = current_val - entry_val
    pnl_pct = ((last - entry) / entry * 100.0) if entry > 0 else 0.0

    init_risk_usdt = max(0.0, (entry - init_sl) * qty)
    at_risk_usdt = max(0.0, (last - sl) * qty) if sl > 0 else 0.0
    locked_profit_usdt = max(0.0, (sl - entry) * qty) if sl > entry else 0.0

    pot_tp1_usdt = max(0.0, (tp1 - entry) * qty) if tp1 > entry else 0.0
    pot_tp2_usdt = max(0.0, (tp2 - entry) * qty) if tp2 > entry else 0.0

    risk_per_unit = max(entry - init_sl, 1e-9)
    reward_per_unit = max(tp1 - entry, 0.0)
    rr_ratio = (reward_per_unit / risk_per_unit) if (entry > init_sl and tp1 > entry) else 0.0

    dist_tp1_pct = ((tp1 - last) / last * 100.0) if (last > 0 and tp1 > 0) else 0.0
    dist_tp2_pct = ((tp2 - last) / last * 100.0) if (last > 0 and tp2 > 0) else 0.0
    dist_sl_pct = ((last - sl) / last * 100.0) if (last > 0 and sl > 0) else 0.0

    total_span = tp1 - sl
    if total_span > 1e-9:
        range_progress_pct = ((last - sl) / total_span) * 100.0
        entry_marker_pct = ((entry - sl) / total_span) * 100.0
    else:
        range_progress_pct = 50.0
        entry_marker_pct = 50.0

    be_trigger_price = entry + ((tp1 - entry) * 0.5) if tp1 > entry else entry
    dist_be_pct = (
        ((be_trigger_price - last) / last * 100.0)
        if (last > 0 and be_trigger_price > last)
        else 0.0
    )

    max_runup_pct = ((highest - entry) / entry * 100.0) if entry > 0 else 0.0
    max_drawdown_pct = ((lowest - entry) / entry * 100.0) if entry > 0 else 0.0
    drawdown_from_peak_pct = ((highest - last) / highest * 100.0) if highest > 0 else 0.0

    trail_pct = float(enriched.get("trailing_stop_pct") or 1.2)
    trailing_candidate = highest * (1.0 - (trail_pct / 100.0))

    elapsed_seconds = 0
    created_raw = enriched.get("created_at")
    if isinstance(created_raw, str) and created_raw:
        try:
            created_dt = datetime.fromisoformat(created_raw)
            elapsed_seconds = max(0, int((datetime.now() - created_dt).total_seconds()))
        except ValueError:
            elapsed_seconds = 0

    enriched.update(
        {
            "highest_price": round(highest, 8),
            "lowest_price": round(lowest, 8),
            "entry_value_usdt": round(entry_val, 2),
            "current_value_usdt": round(current_val, 2),
            "unrealized_pnl_usdt": round(pnl_usdt, 2),
            "unrealized_pnl_pct": round(pnl_pct, 2),
            "initial_risk_usdt": round(init_risk_usdt, 2),
            "at_risk_usdt": round(at_risk_usdt, 2),
            "locked_profit_usdt": round(locked_profit_usdt, 2),
            "potential_profit_tp1_usdt": round(pot_tp1_usdt, 2),
            "potential_profit_tp2_usdt": round(pot_tp2_usdt, 2),
            "risk_reward_ratio": round(rr_ratio, 2),
            "distance_to_tp1_pct": round(dist_tp1_pct, 2),
            "distance_to_tp2_pct": round(dist_tp2_pct, 2),
            "distance_to_sl_pct": round(dist_sl_pct, 2),
            "range_progress_pct": round(min(max(range_progress_pct, 0.0), 100.0), 1),
            "entry_marker_pct": round(min(max(entry_marker_pct, 0.0), 100.0), 1),
            "break_even_trigger_price": round(be_trigger_price, 8),
            "distance_to_be_pct": round(dist_be_pct, 2),
            "max_runup_pct": round(max_runup_pct, 2),
            "max_drawdown_pct": round(max_drawdown_pct, 2),
            "drawdown_from_peak_pct": round(drawdown_from_peak_pct, 2),
            "trailing_stop_candidate": round(trailing_candidate, 8),
            "elapsed_seconds": elapsed_seconds,
            "elapsed_human": format_duration(elapsed_seconds),
            "change_24h_pct": round(float(enriched.get("change_24h_pct") or 0.0), 2),
            "high_24h": round(float(enriched.get("high_24h") or 0.0), 8),
            "low_24h": round(float(enriched.get("low_24h") or 0.0), 8),
            "quote_volume_24h": round(float(enriched.get("quote_volume_24h") or 0.0), 2),
            "bid_price": round(float(enriched.get("bid_price") or 0.0), 8),
            "ask_price": round(float(enriched.get("ask_price") or 0.0), 8),
            "spread_pct": round(float(enriched.get("spread_pct") or 0.0), 4),
        }
    )
    return enriched


def summarize_guard_portfolio(
    enriched_positions: List[Dict[str, Any]],
    execution_logs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    total_invested = sum(p["entry_value_usdt"] for p in enriched_positions)
    total_current = sum(p["current_value_usdt"] for p in enriched_positions)
    total_unrealized_usdt = total_current - total_invested
    total_unrealized_pct = (
        (total_unrealized_usdt / total_invested) * 100.0 if total_invested > 0 else 0.0
    )
    total_at_risk = sum(p["at_risk_usdt"] for p in enriched_positions)
    total_locked_profit = sum(p["locked_profit_usdt"] for p in enriched_positions)
    total_pot_tp1 = sum(p["potential_profit_tp1_usdt"] for p in enriched_positions)
    be_count = sum(1 for p in enriched_positions if p.get("break_even_triggered"))
    trail_count = sum(1 for p in enriched_positions if p.get("trailing_stop_enabled"))

    closed_logs = execution_logs[-30:]
    closed_count = len(closed_logs)
    realized_pnl_usdt = sum(float(log.get("pnl_usdt") or 0.0) for log in closed_logs)
    wins = sum(1 for log in closed_logs if float(log.get("pnl_pct") or 0.0) > 0)
    closed_win_rate = (wins / closed_count * 100.0) if closed_count > 0 else 0.0

    return {
        "active_count": len(enriched_positions),
        "total_invested_usdt": round(total_invested, 2),
        "total_current_value_usdt": round(total_current, 2),
        "total_unrealized_pnl_usdt": round(total_unrealized_usdt, 2),
        "total_unrealized_pnl_pct": round(total_unrealized_pct, 2),
        "total_at_risk_usdt": round(total_at_risk, 2),
        "total_locked_profit_usdt": round(total_locked_profit, 2),
        "total_potential_tp1_usdt": round(total_pot_tp1, 2),
        "break_even_protected_count": be_count,
        "trailing_active_count": trail_count,
        "closed_count": closed_count,
        "realized_pnl_usdt": round(realized_pnl_usdt, 2),
        "closed_win_rate_pct": round(closed_win_rate, 1),
    }
