"""Append-only entry evidence, separate from mutable position protection."""
import json
import math
from datetime import datetime, timezone
from uuid import uuid4


def init_audits(conn):
    conn.executescript('''
        CREATE TABLE IF NOT EXISTS entry_audits (
            id TEXT PRIMARY KEY, schema_version INTEGER NOT NULL,
            symbol TEXT NOT NULL, captured_at TEXT NOT NULL,
            source TEXT NOT NULL, context_json TEXT,
            status TEXT NOT NULL, ledger_id INTEGER UNIQUE, order_id TEXT
        );
        CREATE TABLE IF NOT EXISTS pending_guards (
            symbol TEXT PRIMARY KEY, audit_id TEXT UNIQUE NOT NULL,
            phase TEXT NOT NULL DEFAULT 'awaiting_confirmation'
        );
        CREATE TABLE IF NOT EXISTS entry_buy_plans (
            audit_id TEXT PRIMARY KEY, payload TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS entry_buy_receipts (
            audit_id TEXT PRIMARY KEY, payload TEXT NOT NULL
        );
        CREATE TRIGGER IF NOT EXISTS immutable_buy_plan_update
        BEFORE UPDATE ON entry_buy_plans BEGIN SELECT RAISE(ABORT, 'Buy plan is immutable'); END;
        CREATE TRIGGER IF NOT EXISTS immutable_buy_plan_delete
        BEFORE DELETE ON entry_buy_plans BEGIN SELECT RAISE(ABORT, 'Buy plan is immutable'); END;
        CREATE TRIGGER IF NOT EXISTS immutable_buy_receipt_update
        BEFORE UPDATE ON entry_buy_receipts BEGIN SELECT RAISE(ABORT, 'Buy receipt is immutable'); END;
        CREATE TRIGGER IF NOT EXISTS immutable_buy_receipt_delete
        BEFORE DELETE ON entry_buy_receipts BEGIN SELECT RAISE(ABORT, 'Buy receipt is immutable'); END;
        CREATE TABLE IF NOT EXISTS entry_protection_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT, entry_audit_id TEXT NOT NULL,
            registered_at TEXT NOT NULL, config_json TEXT NOT NULL
        );
        CREATE TRIGGER IF NOT EXISTS immutable_entry_snapshot
        BEFORE UPDATE OF schema_version, symbol, captured_at, source, context_json ON entry_audits
        BEGIN SELECT RAISE(ABORT, 'Entry snapshot is immutable'); END;
        CREATE TRIGGER IF NOT EXISTS immutable_entry_binding
        BEFORE UPDATE ON entry_audits WHEN OLD.status != 'pending'
        BEGIN SELECT RAISE(ABORT, 'Entry binding is immutable'); END;
        CREATE TRIGGER IF NOT EXISTS immutable_entry_delete
        BEFORE DELETE ON entry_audits
        BEGIN SELECT RAISE(ABORT, 'Entry audit cannot be deleted'); END;
        CREATE TRIGGER IF NOT EXISTS immutable_protection_update
        BEFORE UPDATE ON entry_protection_events
        BEGIN SELECT RAISE(ABORT, 'Protection event is immutable'); END;
        CREATE TRIGGER IF NOT EXISTS immutable_protection_delete
        BEFORE DELETE ON entry_protection_events
        BEGIN SELECT RAISE(ABORT, 'Protection event cannot be deleted'); END;
    ''')


class EntryAuditMixin:
    def guard_alerts(self):
        with self._connect() as conn:
            return [dict(row) for row in conn.execute("""
                SELECT p.symbol, p.audit_id AS entry_audit_id, a.captured_at,
                       a.order_id, t.quantity, t.price AS entry_price,
                       b.payload AS buy_plan_json,
                       CASE WHEN a.status = 'filled' THEN 'protection_pending'
                            ELSE p.phase END AS reason
                FROM pending_guards p JOIN entry_audits a ON p.audit_id = a.id
                LEFT JOIN executed_trades t ON t.id = a.ledger_id
                LEFT JOIN entry_buy_plans b ON b.audit_id = a.id
                ORDER BY a.captured_at
            """)]

    def flag_uncertain(self, audit_id):
        with self._connect() as conn:
            conn.execute("UPDATE pending_guards SET phase='reconciliation_required' WHERE audit_id=?", (audit_id,))

    def capture_entry(self, symbol, context, *, reserve=False, buy_plan=None):
        audit_id = uuid4().hex
        if context is not None and context.get('symbol') != symbol:
            raise ValueError('Entry context symbol does not match order')
        payload = json.dumps(context, ensure_ascii=False, allow_nan=False) if context is not None else None
        with self._connect() as conn:
            conn.execute('INSERT INTO entry_audits VALUES (?, ?, ?, ?, ?, ?, ?, NULL, NULL)',
                         (audit_id, 1, symbol, datetime.now(timezone.utc).isoformat(),
                          'unverified_client' if context is not None else 'unavailable', payload, 'pending'))
            if reserve:
                if conn.execute('SELECT 1 FROM manual_sell_locks LIMIT 1').fetchone():
                    raise ValueError('A manual sale requires reconciliation before buying')
                if conn.execute('SELECT 1 FROM pending_guards LIMIT 1').fetchone():
                    raise ValueError('Account has a pending order; reconcile before another buy')
                if not conn.execute("INSERT OR IGNORE INTO pending_guards(symbol,audit_id) VALUES (?,?)",
                                    (symbol, audit_id)).rowcount:
                    raise ValueError("Existing order requires protection or reconciliation")
            if buy_plan is not None:
                conn.execute('INSERT INTO entry_buy_plans VALUES (?, ?)',
                             (audit_id, json.dumps(dict(buy_plan, client_order_id='erq'+audit_id),
                                                   ensure_ascii=False, allow_nan=False)))
        return audit_id

    def preserve_buy_receipt(self, audit_id, result):
        payload = json.dumps(result, ensure_ascii=False, allow_nan=False)
        with self._connect() as conn:
            row = conn.execute('SELECT payload FROM entry_buy_receipts WHERE audit_id=?', (audit_id,)).fetchone()
            if row and row['payload'] != payload:
                raise ValueError('Conflicting buy receipt; reservation retained')
            if not row:
                conn.execute('INSERT INTO entry_buy_receipts VALUES (?,?)', (audit_id, payload))

    def buy_recovery(self, audit_id):
        with self._connect() as conn:
            row = conn.execute('''SELECT a.*, b.payload AS plan_json, r.payload AS receipt_json,
                p.audit_id AS reserved FROM entry_audits a
                JOIN entry_buy_plans b ON b.audit_id=a.id
                LEFT JOIN entry_buy_receipts r ON r.audit_id=a.id
                LEFT JOIN pending_guards p ON p.audit_id=a.id WHERE a.id=?''', (audit_id,)).fetchone()
            if not row:
                raise ValueError('No recoverable buy plan')
            result = dict(row)
            result['plan'] = json.loads(row['plan_json'])
            result['receipt'] = json.loads(row['receipt_json']) if row['receipt_json'] else None
            return result

    def fail_entry(self, audit_id):
        with self._connect() as conn:
            conn.execute("UPDATE entry_audits SET status = 'failed' WHERE id = ? AND status = 'pending'", (audit_id,))

            conn.execute("""DELETE FROM pending_guards WHERE audit_id = ?
                          AND EXISTS (SELECT 1 FROM entry_audits WHERE id=? AND status='failed')""",
                         (audit_id, audit_id))

    def _bind_entry(self, conn, audit_id, ledger_id, order_id, symbol):
        updated = conn.execute("UPDATE entry_audits SET status = 'filled', ledger_id = ?, order_id = ? WHERE id = ? AND symbol = ? AND status = 'pending'",
                               (ledger_id, order_id, audit_id, symbol)).rowcount
        if updated != 1:
            raise ValueError('Entry audit is missing, mismatched or already bound')

    def _entry_for_trade(self, conn, trade_id):
        row = conn.execute('SELECT * FROM entry_audits WHERE ledger_id = ?', (trade_id,)).fetchone()
        if row is None:
            return None
        result = dict(row)
        result['context'] = json.loads(result.pop('context_json')) if row['context_json'] else None
        result['protection_events'] = [dict(id=r['id'], registered_at=r['registered_at'], config=json.loads(r['config_json']))
                                       for r in conn.execute('SELECT * FROM entry_protection_events WHERE entry_audit_id = ? ORDER BY id', (row['id'],))]
        return result

    def validate_guard_binding(self, *, entry_audit_id, order_id, symbol, timeframe, quantity, entry_price):
        with self._connect() as conn:
            row = conn.execute('''SELECT a.*, t.quantity, t.price, t.usdt_amount, r.payload AS receipt_json
                FROM entry_audits a JOIN executed_trades t ON t.id = a.ledger_id
                LEFT JOIN entry_buy_receipts r ON r.audit_id=a.id WHERE a.id = ?''', (entry_audit_id,)).fetchone()
        if row is None or row['order_id'] != order_id or row['symbol'] != symbol:
            raise ValueError('Protection must reference the exact filled order')
        context = json.loads(row['context_json']) if row['context_json'] else {}
        if context.get('timeframe') != timeframe:
            raise ValueError('Protection timeframe does not match entry snapshot')
        if not math.isclose(quantity, row['quantity'], rel_tol=1e-8) or not math.isclose(entry_price, row['price'], rel_tol=1e-8):
            raise ValueError('Protection quantity or entry price does not match fill')
        receipt = json.loads(row['receipt_json']) if row['receipt_json'] else None
        return dict(entry_cost_usdt=row['usdt_amount'], entry_cost_verified=receipt is not None
                    and receipt.get('costs_verified') is True)

    def record_protection(self, audit_id, config):
        with self._connect() as conn:
            conn.execute('INSERT INTO entry_protection_events (entry_audit_id, registered_at, config_json) VALUES (?, ?, ?)',
                         (audit_id, datetime.now(timezone.utc).isoformat(), json.dumps(config, ensure_ascii=False, allow_nan=False)))
            conn.execute("DELETE FROM pending_guards WHERE audit_id=?", (audit_id,))
