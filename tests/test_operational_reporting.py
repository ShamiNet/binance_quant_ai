import json
import sqlite3
from contextlib import closing
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from analysis.operational_status import operational_status, pending_buys, period_pnl, worker_status


class OperationalReportingTests(unittest.TestCase):
    def setUp(self):
        self.at=datetime(2026,12,16,12,tzinfo=timezone.utc)
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name)/'ledger.db'

    def test_worker_stale_failure_disabled_and_missing_heartbeat_are_distinct(self):
        state=dict(monitoring=True,last_cycle=(self.at-timedelta(seconds=31)).isoformat())
        self.assertEqual(worker_status(state,True,10,self.at)['status'],'stale')
        self.assertEqual(worker_status(state,False,30,self.at)['status'],'stopped')
        self.assertEqual(worker_status(dict(state,error='mock'),True,30,self.at)['status'],'error')
        self.assertEqual(worker_status(dict(state,last_cycle=None),True,30,self.at)['status'],'unconfirmed')
        self.assertEqual(worker_status(dict(state,monitoring=False),True,30,self.at)['status'],'disabled')

    def test_ambiguous_orders_and_disabled_guard_are_not_green(self):
        worker=(None,False,30)
        report=operational_status(worker,worker,dict(guard_enabled=False,
            positions={'BTC':{'status':'CLOSURE_REVIEW'}}),1,self.at)
        self.assertEqual(report['status'],'attention_required')
        self.assertEqual(report['model_drift_status'],'not_measured')
        self.assertIn('account:buy_reconciliation_required',report['problems'])
        self.assertIn('guard:disabled_with_open_positions',report['problems'])

    def test_missing_ledger_does_not_create_file_or_invent_zero_profit(self):
        self.assertEqual(period_pnl(self.path,self.at)['status'],'unavailable')
        self.assertIsNone(pending_buys(self.path))
        self.assertFalse(self.path.exists())

    def test_daily_weekly_use_verified_net_fills_without_counting_legacy_gross(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executescript('''CREATE TABLE executed_trades(id INTEGER PRIMARY KEY,side TEXT,timestamp_utc TEXT);
                CREATE TABLE guard_closures(ledger_id INTEGER,snapshot_json TEXT);
                CREATE TABLE pending_guards(symbol TEXT);''')
            for index,stamp,pnl,verified in [(1,'2026-12-16T10:00:00+00:00',-.2,True),
                    (2,'2026-12-15T10:00:00+00:00',.5,True),(3,'2026-12-16T10:05:00+00:00',10,False),
                    (4,'2026-12-13T10:00:00+00:00',20,True)]:
                db.execute('INSERT INTO executed_trades VALUES (?,?,?)',(index,'SELL',stamp))
                db.execute('INSERT INTO guard_closures VALUES (?,?)',(index,json.dumps(dict(
                    pnl_basis='net_verified_costs' if verified else 'guard_entry_before_fees',net_pnl_usdt=pnl))))
        report=period_pnl(self.path,self.at)
        daily=report['periods']['daily'];weekly=report['periods']['weekly']
        self.assertEqual(daily['verified_net_pnl_usdt'],-.2)
        self.assertEqual(daily['unverified_records'],1)
        self.assertEqual(weekly['verified_net_pnl_usdt'],.3)
        self.assertEqual(weekly['verified_sells'],2)
        self.assertEqual(pending_buys(self.path),0)
        json.dumps(report,allow_nan=False)
