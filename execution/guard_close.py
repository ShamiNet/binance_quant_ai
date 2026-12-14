"""Persist filled results before bookkeeping; never sell again on journal failure."""
import math
from datetime import datetime, timezone
from storage.trade_ledger import TradeLedger


def confirmed_close_snapshot(log):
    result = log.get('order_result') or {}
    try:
        price = float(result.get('avg_price') or 0)
        quantity = float(result.get('filled_qty') or 0)
        proceeds = float(result.get('received_usdt') or 0)
        entry = float(log['entry_price'])
        if not all(math.isfinite(v) and v > 0 for v in (price, quantity, proceeds, entry)):
            return dict(log)
        if result.get('status') not in ('executed', 'filled', 'FILLED') or result.get('side') != 'SELL':
            return dict(log)
        pnl = proceeds - entry * quantity
        return dict(log, trigger_price=log.get('trigger_price', log.get('exit_price')),
                    exit_price=price, quantity=quantity, pnl_usdt=round(pnl, 2),
                    pnl_pct=round(pnl / (entry * quantity) * 1e2, 2),
                    highest_price=log.get('highest_price'), stop_history=log.get('stop_history'),
                    evidence_source=log.get('evidence_source', 'legacy_execution_result'),
                    pnl_basis='guard_entry_before_fees')
    except (TypeError, ValueError, KeyError):
        return dict(log)


def finalize_guard_close(manager, symbol, position):
    result = position['pending_close']['order_result']
    quantity = float(result.get('filled_qty') or 0)
    price = float(result.get('avg_price') or 0)
    proceeds = float(result.get('received_usdt') or 0)
    if (str(result.get('symbol', symbol)) != symbol or result.get('side') != 'SELL'
            or result.get('status') not in ('executed', 'filled', 'FILLED')
            or result.get('exchange_status') not in ('closed', 'canceled', 'expired', 'rejected')
            or not all(math.isfinite(v) and v > 0 for v in (quantity, price, proceeds))
            or quantity > float(position['quantity']) + 1e-8):
        position['status'] = 'CLOSURE_REVIEW'
        raise ValueError('Sell response needs reconciliation; automatic retry blocked')
    snapshot = dict(position['pending_close'], symbol=symbol, quantity=quantity,
                    exit_price=price, entry_price=position['entry_price'],
                    highest_price=position['highest_price'],
                    stop_loss=position['stop_loss'],
                    initial_stop_loss=position['initial_stop_loss'],
                    timeframe=position.get('timeframe'),
                    stop_history=position.get('stop_history', []),
                    market_source='spot_testnet',
                    evidence_source='guard_snapshot',
                    time=datetime.now(timezone.utc).isoformat())
    ledger = manager.ledger if manager.ledger is not None else TradeLedger()
    saved = ledger.record_guard_close(snapshot)
    if not any(row.get('order_result', {}).get('order_id') == result.get('order_id')
               and row.get('symbol') == symbol for row in manager.execution_logs):
        manager.execution_logs.append(saved)
    remainder = float(position['quantity']) - quantity
    if remainder > 1e-8:
        position['quantity'] = remainder
        position['status'] = 'ACTIVE'
        position.pop('pending_close', None)
    else:
        del manager.positions[symbol]
    return saved
