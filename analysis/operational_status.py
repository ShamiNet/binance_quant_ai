"""Passive diagnostics and verified-cost P&L reports. No trading or notifications."""
import json
import math
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path


def worker_status(state, running, interval, now):
    if state is None:
        return dict(status='not_loaded', running=running, age_seconds=None)
    if state.get('monitoring') is not True:
        return dict(status='disabled', running=running, age_seconds=None)
    try:
        timestamp = datetime.fromisoformat(state['last_cycle'].replace('Z', '+00:00'))
        if timestamp.tzinfo is None:
            raise ValueError('Timezone unavailable')
        age = (now-timestamp.astimezone(timezone.utc)).total_seconds()
        if not math.isfinite(age) or age < 0:
            raise ValueError('Invalid heartbeat')
    except (ValueError, KeyError, TypeError, AttributeError):
        return dict(status='unconfirmed', running=running, age_seconds=None)
    errors = sum(c.get('status') == 'error' for c in state.get('candidates', {}).values())
    status = 'stopped' if not running else 'error' if state.get('error') or errors else 'stale' if age>3*interval else 'current'
    return dict(status=status, running=running, age_seconds=round(age, 2),
                stale_after_seconds=3*interval, candidate_errors=errors)


def operational_status(fifteen, five, guard, pending, at=None, manual_pending=0):
    at = at or datetime.now(timezone.utc)
    workers = {key: worker_status(state, running, interval, at)
               for key, (state, running, interval) in {'paper15':fifteen, 'paper5':five}.items()}
    review = sum(p.get('status') in ('CLOSING', 'CLOSURE_REVIEW') for p in guard.get('positions', {}).values())
    problems = [f'{key}:{value["status"]}' for key,value in workers.items()
                if value['status'] in ('stopped', 'error', 'stale', 'unconfirmed')]
    if review: problems.append('guard:sell_reconciliation_required')
    if pending: problems.append('account:buy_reconciliation_required')
    if pending is None: problems.append('account:pending_orders_unconfirmed')
    if manual_pending: problems.append('account:manual_sell_reconciliation_required')
    if manual_pending is None: problems.append('account:manual_sell_status_unconfirmed')
    if guard.get('positions') and guard.get('guard_enabled') is not True:
        problems.append('guard:disabled_with_open_positions')
    return dict(checked_at=at.isoformat(), status='attention_required' if problems else 'no_detected_runtime_alerts',
                workers=workers, reconciliation=dict(pending_buys=pending,pending_guard_sells=review,
                                                     pending_manual_sells=manual_pending),
                problems=problems, model_drift_status='not_measured',
                warning='Passive snapshot; absence of an alert does not certify exchange connectivity or order protection.')


def period_pnl(database, at=None):
    """UTC calendar day/week, verified closed fills only; missing evidence is explicit."""
    at = at or datetime.now(timezone.utc)
    start = at.replace(hour=0, minute=0, second=0, microsecond=0)
    windows = {'daily':start,'weekly':start-timedelta(days=start.weekday())}
    path = Path(database)
    if not path.is_file():
        return dict(status='unavailable', reason='ledger_missing')
    try:
        with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)) as db:
            rows = db.execute('''SELECT t.timestamp_utc,c.snapshot_json FROM executed_trades t
                LEFT JOIN guard_closures c ON c.ledger_id=t.id WHERE t.side='SELL' ''').fetchall()
    except sqlite3.Error:
        return dict(status='unavailable',reason='ledger_schema_or_read_error')
    result = {}
    for label,lower in windows.items():
        count = verified = unknown = 0
        net = 0.
        for timestamp,payload in rows:
            try:
                stamp = datetime.fromisoformat(timestamp.replace('Z','+00:00'))
                if stamp.tzinfo is None: raise ValueError('Unzoned trade')
                if not lower <= stamp <= at: continue
                count += 1
                snapshot = json.loads(payload) if payload else {}
                pnl = snapshot.get('net_pnl_usdt')
                if (snapshot.get('pnl_basis') != 'net_verified_costs' or isinstance(pnl,bool)
                        or not isinstance(pnl,(int,float)) or not math.isfinite(pnl)):
                    unknown += 1
                    continue
                verified += 1; net += pnl
            except (ValueError,TypeError,AttributeError):
                unknown += 1
        result[label] = dict(start_utc=lower.isoformat(),end_utc=at.isoformat(),closed_sells=count,
                             verified_sells=verified,unverified_records=unknown,
                             verified_net_pnl_usdt=round(net,8) if verified else None,
                             coverage='complete_for_recorded_sells' if count and not unknown else 'incomplete_or_no_trades')
    return dict(status='measured', timezone='UTC', periods=result,
                warning='Recorded verified fills only; external or unrecorded orders are not included.')


def pending_buys(database):
    return _pending_count(database,'pending_guards')


def pending_manual_sells(database):
    return _pending_count(database,'manual_sell_locks')


def _pending_count(database, table):
    path = Path(database)
    if not path.is_file(): return None
    try:
        with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)) as db:
            return db.execute('SELECT COUNT(*) FROM '+table).fetchone()[0]
    except sqlite3.Error:
        return None
