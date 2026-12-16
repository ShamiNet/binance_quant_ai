"""Durable manual-sale identity and receipt; reservations survive restart."""
import json
import math
from datetime import datetime, timezone


def init_manual_sells(conn):
    conn.executescript('''
        CREATE TABLE IF NOT EXISTS manual_sell_intents(
            request_id TEXT PRIMARY KEY, symbol TEXT NOT NULL, plan_json TEXT NOT NULL,
            phase TEXT NOT NULL, receipt_json TEXT, ledger_id INTEGER, created_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS manual_sell_locks(symbol TEXT PRIMARY KEY, request_id TEXT UNIQUE NOT NULL);
        CREATE TRIGGER IF NOT EXISTS immutable_manual_sell_plan
        BEFORE UPDATE OF symbol,plan_json ON manual_sell_intents
        BEGIN SELECT RAISE(ABORT,'Manual sale plan is immutable'); END;
        CREATE TRIGGER IF NOT EXISTS immutable_manual_sell_receipt
        BEFORE UPDATE OF receipt_json ON manual_sell_intents
        WHEN OLD.receipt_json IS NOT NULL AND NEW.receipt_json != OLD.receipt_json
        BEGIN SELECT RAISE(ABORT,'Manual sale receipt is immutable'); END;
    ''')


class ManualSellMixin:
    def manual_sell_alerts(self):
        with self._connect() as conn:
            return [dict(row) for row in conn.execute('''SELECT i.request_id,i.symbol,i.phase,i.created_at,
                'manual_sell_reconciliation_required' AS reason FROM manual_sell_intents i
                JOIN manual_sell_locks l ON l.request_id=i.request_id''')]

    def manual_sell_pending(self, symbol):
        with self._connect() as conn:
            return conn.execute('SELECT 1 FROM manual_sell_locks WHERE symbol=?',(symbol,)).fetchone() is not None

    def manual_sell(self, request_id):
        with self._connect() as conn:
            row=conn.execute('SELECT * FROM manual_sell_intents WHERE request_id=?',(request_id,)).fetchone()
        return None if row is None else dict(row,plan=json.loads(row['plan_json']),
                    receipt=json.loads(row['receipt_json']) if row['receipt_json'] else None)

    def reserve_manual_sell(self, request_id, symbol, plan):
        with self._connect() as conn:
            conn.execute("INSERT INTO manual_sell_intents VALUES (?,?,?,'prepared',NULL,NULL,?)",
                         (request_id,symbol,json.dumps(plan,allow_nan=False),datetime.now(timezone.utc).isoformat()))
            if (conn.execute('SELECT 1 FROM pending_guards LIMIT 1').fetchone()
                    or conn.execute('SELECT 1 FROM manual_sell_locks LIMIT 1').fetchone()):
                raise ValueError('An account order still requires reconciliation')
            conn.execute('INSERT INTO manual_sell_locks VALUES (?,?)',(symbol,request_id))

    def manual_sell_uncertain(self, request_id):
        with self._connect() as conn:
            conn.execute("UPDATE manual_sell_intents SET phase='uncertain' WHERE request_id=? AND phase='prepared'",(request_id,))

    def save_manual_sell_receipt(self, request_id, receipt):
        payload=json.dumps(receipt,sort_keys=True,allow_nan=False)
        with self._connect() as conn:
            row=conn.execute('SELECT receipt_json FROM manual_sell_intents WHERE request_id=?',(request_id,)).fetchone()
            if row is None:raise ValueError('Missing sale intent')
            if row['receipt_json'] is not None and row['receipt_json']!=payload:
                raise ValueError('Conflicting sale receipt')
            conn.execute("UPDATE manual_sell_intents SET receipt_json=?,phase='filled' WHERE request_id=? AND phase NOT IN ('resolved','empty','failed')",(payload,request_id))

    def finish_manual_sell(self, request_id, phase):
        if phase not in ('resolved','empty','failed'):raise ValueError('Invalid sale resolution')
        with self._connect() as conn:
            row=conn.execute('SELECT phase,receipt_json FROM manual_sell_intents WHERE request_id=?',(request_id,)).fetchone()
            if row is None:raise ValueError('Missing sale intent')
            if phase in ('empty','failed') and row['receipt_json'] is not None:
                raise ValueError('Filled evidence cannot be released as empty')
            if row['phase'] in ('resolved','empty','failed') and row['phase']!=phase:
                raise ValueError('Sale outcome already finalized')
            conn.execute('UPDATE manual_sell_intents SET phase=? WHERE request_id=?',(phase,request_id))
            conn.execute('DELETE FROM manual_sell_locks WHERE request_id=?',(request_id,))

    def book_unprotected_manual_sell(self, request_id):
        with self._connect() as conn:
            row=conn.execute('SELECT * FROM manual_sell_intents WHERE request_id=?',(request_id,)).fetchone()
            if row['ledger_id'] is not None:return row['ledger_id']
            receipt=json.loads(row['receipt_json'])
            quantity,price,proceeds=map(float,(receipt['filled_qty'],receipt['avg_price'],receipt['received_usdt']))
            if not all(math.isfinite(v) and v>0 for v in (quantity,price,proceeds)):
                raise ValueError('Invalid confirmed sale evidence')
            if conn.execute("SELECT 1 FROM executed_trades WHERE symbol=? AND order_id=? AND side='SELL'",(row['symbol'],receipt['order_id'])).fetchone():
                raise ValueError('Existing sale must be reconciled before booking')
            # Untracked acquisition cost is unknown: record proceeds, not invented P&L.
            cursor=conn.execute('''INSERT INTO executed_trades
                (order_id,symbol,side,quantity,price,usdt_amount,realized_pnl_usdt,realized_pnl_pct,timestamp_utc)
                VALUES (?,?,'SELL',?,?,?,NULL,NULL,?)''',
                (receipt['order_id'],row['symbol'],quantity,price,proceeds,datetime.now(timezone.utc).isoformat()))
            conn.execute("UPDATE manual_sell_intents SET ledger_id=?,phase='resolved' WHERE request_id=?",(cursor.lastrowid,request_id))
            conn.execute('DELETE FROM manual_sell_locks WHERE request_id=?',(request_id,))
            return cursor.lastrowid

    def manual_sell_guard_close(self, request_id):
        intent=self.manual_sell(request_id)
        with self._connect() as conn:
            row=conn.execute('SELECT ledger_id,snapshot_json FROM guard_closures WHERE symbol=? AND order_id=?',
                             (intent['symbol'],intent['receipt']['order_id'])).fetchone()
        if row is None:return None
        if json.loads(row['snapshot_json'])['order_result']!=intent['receipt']:
            raise ValueError('Conflicting guard sale evidence')
        return row['ledger_id']
