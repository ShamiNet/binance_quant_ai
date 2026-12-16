"""Atomic, idempotent filled-order ledger and immutable guard evidence."""
import json
import math
from datetime import datetime, timezone
from execution.costs import close_cost_basis


def init_guard_closures(conn):
    conn.executescript('''
        CREATE TABLE IF NOT EXISTS guard_closures (
            symbol TEXT NOT NULL, order_id TEXT NOT NULL,
            ledger_id INTEGER NOT NULL UNIQUE, snapshot_json TEXT NOT NULL,
            PRIMARY KEY(symbol, order_id)
        );
        CREATE TRIGGER IF NOT EXISTS immutable_guard_close_update
        BEFORE UPDATE ON guard_closures
        BEGIN SELECT RAISE(ABORT, 'Guard close evidence is immutable'); END;
        CREATE TRIGGER IF NOT EXISTS immutable_guard_close_delete
        BEFORE DELETE ON guard_closures
        BEGIN SELECT RAISE(ABORT, 'Guard close evidence is immutable'); END;
    ''')


class GuardClosureMixin:
    def record_guard_close(self, snapshot):
        symbol = snapshot['symbol']
        order_id = str(snapshot['order_result']['order_id'])
        quantity = float(snapshot['quantity'])
        price = float(snapshot['exit_price'])
        proceeds = float(snapshot['order_result']['received_usdt'])
        entry = float(snapshot['entry_price'])
        if not order_id or order_id in ('N/A', 'None') or not all(math.isfinite(v) and v > 0 for v in (quantity, price, proceeds, entry)):
            raise ValueError('Confirmed finite fill values are required')
        cost, basis, verified = close_cost_basis(snapshot, quantity)
        pnl = proceeds - cost
        snapshot = dict(snapshot, pnl_usdt=round(pnl, 2),
                        pnl_pct=round(pnl / cost * 1e2, 2),
                        net_pnl_usdt=round(pnl, 8) if verified else None,
                        pnl_basis=basis)
        payload = json.dumps(snapshot, ensure_ascii=False, allow_nan=False)
        with self._connect() as conn:
            existing = conn.execute('SELECT snapshot_json FROM guard_closures WHERE symbol=? AND order_id=?', (symbol, order_id)).fetchone()
            if existing:
                previous = json.loads(existing['snapshot_json'])
                if previous['order_result'] != snapshot['order_result']:
                    raise ValueError('Order evidence differs from recorded fill')
                return previous
            duplicates = conn.execute("SELECT id, quantity, price FROM executed_trades WHERE symbol=? AND order_id=? AND side='SELL'", (symbol, order_id)).fetchall()
            if duplicates:
                if len(duplicates) != 1 or duplicates[0]['quantity'] != quantity or duplicates[0]['price'] != price:
                    raise ValueError('Conflicting existing sell record')
                ledger_id = duplicates[0]['id']
            else:
                cursor = conn.execute('''INSERT INTO executed_trades
                    (order_id,symbol,side,quantity,price,usdt_amount,realized_pnl_usdt,realized_pnl_pct,timestamp_utc)
                    VALUES (?,?,'SELL',?,?,?,?,?,?)''',
                    (order_id, symbol, quantity, price, proceeds, round(pnl, 4), snapshot['pnl_pct'],
                     snapshot.get('time') or datetime.now(timezone.utc).isoformat()))
                ledger_id = cursor.lastrowid
            conn.execute('INSERT INTO guard_closures VALUES (?,?,?,?)', (symbol, order_id, ledger_id, payload))
        return snapshot

    def _guard_close_for_trade(self, conn, trade_id):
        row = conn.execute('SELECT snapshot_json FROM guard_closures WHERE ledger_id=?', (trade_id,)).fetchone()
        return json.loads(row['snapshot_json']) if row else None
