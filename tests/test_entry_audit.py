import gc
import asyncio
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from storage.trade_ledger import TradeLedger


class EntryAuditTests(unittest.TestCase):
    def test_context_schema_version_matches_client_and_rejects_unknown(self):
        from api.entry_context import EntryContext
        from pydantic import ValidationError
        payload = dict(symbol='SOL/USDT', timeframe='1h', schema_version=1)
        self.assertEqual(EntryContext(**payload).schema_version, 1)
        with self.assertRaises(ValidationError):
            EntryContext(**(payload | {'schema_version': 2}))

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(gc.collect)
        self.path = Path(self.temp.name) / 'ledger.db'
        self.ledger = TradeLedger(self.path)

    def test_snapshot_is_immutable_and_bound_atomically(self):
        context = {'symbol': 'SOL/USDT', 'timeframe': '1h', 'recommendation_action': 'BUY'}
        audit = self.ledger.capture_entry('SOL/USDT', context)
        context['recommendation_action'] = 'SELL'
        trade = self.ledger.record_buy('order-a', 'SOL/USDT', 2., 58.26, 116.52, entry_audit_id=audit)
        row = self.ledger.get_summary()['trades'][0]
        self.assertEqual(row['id'], trade)
        self.assertEqual(row['entry_audit']['context']['recommendation_action'], 'BUY')
        self.assertEqual(row['entry_audit']['source'], 'unverified_client')
        with self.assertRaises(ValueError):
            self.ledger.record_buy('order-b', 'SOL/USDT', 2., 58.26, 116.52, entry_audit_id=audit)
        self.assertEqual(len(self.ledger.get_summary()['trades']), 1)

    def test_legacy_trade_stays_unknown(self):
        self.ledger.record_buy('old', 'SOL/USDT', 2., 58.26, 116.52)
        self.assertIsNone(self.ledger.get_summary()['trades'][0]['entry_audit'])
        TradeLedger(self.path)
        self.assertIsNone(self.ledger.get_summary()['trades'][0]['entry_audit'])

    def test_wrong_order_symbol_timeframe_and_quantity_cannot_bind_guard(self):
        audit = self.ledger.capture_entry('SOL/USDT', {'symbol': 'SOL/USDT', 'timeframe': '1h'})
        self.ledger.record_buy('order-a', 'SOL/USDT', 2., 58.26, 116.52, entry_audit_id=audit)
        values = dict(entry_audit_id=audit, order_id='order-a', symbol='SOL/USDT', timeframe='1h', quantity=2., entry_price=58.26)
        self.ledger.validate_guard_binding(**values)
        for key, wrong in [('order_id', 'other'), ('symbol', 'BTC/USDT'), ('timeframe', '4h'), ('quantity', 3.), ('entry_price', 59.)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.ledger.validate_guard_binding(**(values | {key: wrong}))

    def test_failed_attempt_does_not_invent_trade(self):
        audit = self.ledger.capture_entry('SOL/USDT', None)
        self.ledger.fail_entry(audit)
        self.assertEqual(self.ledger.get_summary()['trades'], [])
        with sqlite3.connect(self.path) as conn:
            self.assertEqual(conn.execute('SELECT status FROM entry_audits').fetchone()[0], 'failed')

    def test_existing_database_migration_is_additive(self):
        legacy = Path(self.temp.name) / 'legacy.db'
        with sqlite3.connect(legacy) as conn:
            conn.execute('CREATE TABLE executed_trades (id INTEGER PRIMARY KEY, order_id TEXT, symbol TEXT, side TEXT, quantity REAL, price REAL, usdt_amount REAL, realized_pnl_usdt REAL, realized_pnl_pct REAL, timestamp_utc TEXT)')
            conn.execute("INSERT INTO executed_trades VALUES (1, 'legacy', 'SOL/USDT', 'BUY', 2., 58.26, 116.52, NULL, NULL, 'older')")
        migrated = TradeLedger(legacy)
        row = migrated.get_summary()['trades'][0]
        self.assertEqual(row['order_id'], 'legacy')
        self.assertIsNone(row['entry_audit'])
        with migrated._connect() as conn:
            self.assertEqual(len(conn.execute('PRAGMA table_info(executed_trades)').fetchall()), 10)

    def test_database_rejects_snapshot_mutation(self):
        self.ledger.capture_entry('SOL/USDT', None)
        with sqlite3.connect(self.path) as conn, self.assertRaises(sqlite3.IntegrityError):
            conn.execute("UPDATE entry_audits SET context_json = '{}' ")


class EntryAuditRouteTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        import importlib
        from types import SimpleNamespace
        from unittest.mock import patch
        with patch('execution.risk_manager.AdvancedRiskManager', return_value=SimpleNamespace()), patch('notifications.telegram_bot_handler.InteractiveTelegramBot', return_value=SimpleNamespace()):
            self.server = importlib.import_module('api.server')
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.ledger = TradeLedger(Path(self.temp.name) / 'ledger.db')
        from execution.risk_manager import AdvancedRiskManager
        from unittest.mock import Mock
        self.manager = AdvancedRiskManager(Path(self.temp.name) / 'guards.json')
        self.manager.ensure_started = Mock()

    def buy_request(self, **kwargs):
        kwargs.setdefault('protection', dict(reference_entry=58.26, stop_loss=55., take_profit_1=65.))
        return self.server.ExecuteBuyRequest(**kwargs)

    async def test_captured_before_mocked_exchange_and_bound_after_fill(self):
        from types import SimpleNamespace
        from unittest.mock import AsyncMock, patch
        async def buy(**kwargs):
            with self.ledger._connect() as conn:
                self.assertEqual(conn.execute('SELECT status FROM entry_audits').fetchone()[0], 'pending')
            return dict(order_id='order-a', filled_qty=2., avg_price=58.26, cost_usdt=116.52)
        executor = SimpleNamespace(execute_market_buy=buy, get_usdt_balance=AsyncMock(return_value=1000.), close=AsyncMock())
        req = self.buy_request(symbol='SOL', usdt_amount=116.52, confirmed=True,
            entry_context=dict(symbol='SOL', timeframe='1h', recommendation_action='BUY', stop_loss=55.))
        with patch.object(self.server, 'TradeLedger', return_value=self.ledger), patch.object(self.server, 'SpotTestnetExecutor', return_value=executor), patch.object(self.server, '_risk_manager', self.manager):
            result = await self.server.execute_testnet_buy(req)
        self.assertEqual(result['entry_audit_status'], 'filled')
        self.assertEqual(self.ledger.get_summary()['trades'][0]['entry_audit']['context']['stop_loss'], 55.)

    async def test_mismatched_context_never_reaches_exchange(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from fastapi import HTTPException
        req = self.buy_request(symbol='SOL', usdt_amount=116.52, confirmed=True,
            entry_context=dict(symbol='BTC', timeframe='1h'))
        with patch.object(self.server, 'TradeLedger', return_value=self.ledger), patch.object(self.server, 'SpotTestnetExecutor', side_effect=AssertionError('Exchange reached')), patch.object(self.server, '_risk_manager', self.manager), self.assertRaises(HTTPException):
            await self.server.execute_testnet_buy(req)

    async def test_exchange_failure_retains_failed_evidence_without_trade(self):
        from types import SimpleNamespace
        from unittest.mock import AsyncMock, patch
        from fastapi import HTTPException
        executor = SimpleNamespace(get_usdt_balance=AsyncMock(return_value=1000.), execute_market_buy=AsyncMock(side_effect=RuntimeError('mock rejection')), close=AsyncMock())
        req = self.buy_request(symbol='SOL', usdt_amount=116.52, confirmed=True)
        with patch.object(self.server, 'TradeLedger', return_value=self.ledger), patch.object(self.server, 'SpotTestnetExecutor', return_value=executor), patch.object(self.server, '_risk_manager', self.manager), self.assertRaises(HTTPException):
            await self.server.execute_testnet_buy(req)
        with self.ledger._connect() as conn:
            self.assertEqual(conn.execute('SELECT status FROM entry_audits').fetchone()[0], 'failed')
        self.assertEqual(self.ledger.get_summary()['trades'], [])

    async def test_bound_guard_records_effective_config_separately(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        audit = self.ledger.capture_entry('SOL/USDT', {'symbol': 'SOL/USDT', 'timeframe': '1h', 'stop_loss': 55.})
        self.ledger.record_buy('order-a', 'SOL/USDT', 2., 58.26, 116.52, entry_audit_id=audit)
        manager = SimpleNamespace(_evaluation_lock=asyncio.Lock(),guard_enabled=True, ensure_started=lambda: None, register_position=lambda **kwargs: dict(kwargs, initial_stop_loss=56.))
        req = self.server.GuardRegisterRequest(symbol='SOL', quantity=2., entry_price=58.26, stop_loss=56., take_profit_1=65., timeframe='1h', entry_audit_id=audit, order_id='order-a')
        with patch.object(self.server, 'TradeLedger', return_value=self.ledger), patch.object(self.server, '_risk_manager', manager):
            result = await self.server.register_guarded_position(req)
        entry = self.ledger.get_summary()['trades'][0]['entry_audit']
        self.assertEqual(result['protection_audit_status'], 'recorded')
        self.assertEqual(entry['context']['stop_loss'], 55.)
        self.assertEqual(entry['protection_events'][0]['config']['initial_stop_loss'], 56.)

    async def test_bad_guard_binding_does_not_activate_protection(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from fastapi import HTTPException
        manager = SimpleNamespace(_evaluation_lock=asyncio.Lock(),guard_enabled=True, ensure_started=Mock(), register_position=Mock())
        req = self.server.GuardRegisterRequest(symbol='SOL', quantity=2., entry_price=58.26, stop_loss=56., take_profit_1=65., entry_audit_id='missing', order_id='wrong')
        with patch.object(self.server, 'TradeLedger', return_value=self.ledger), patch.object(self.server, '_risk_manager', manager), self.assertRaises(HTTPException):
            await self.server.register_guarded_position(req)
        manager.ensure_started.assert_not_called()
        manager.register_position.assert_not_called()

    async def test_close_failure_does_not_hide_fill_or_suggest_order_retry(self):
        from types import SimpleNamespace
        from unittest.mock import AsyncMock, patch
        executor = SimpleNamespace(get_usdt_balance=AsyncMock(return_value=1000.), execute_market_buy=AsyncMock(return_value=dict(order_id='order-a', filled_qty=2., avg_price=58.26, cost_usdt=116.52)), close=AsyncMock(side_effect=RuntimeError('mock cleanup failure')))
        req = self.buy_request(symbol='SOL', usdt_amount=116.52, confirmed=True)
        with patch.object(self.server, 'TradeLedger', return_value=self.ledger), patch.object(self.server, 'SpotTestnetExecutor', return_value=executor), patch.object(self.server, '_risk_manager', self.manager):
            result = await self.server.execute_testnet_buy(req)
        self.assertEqual(result['entry_audit_status'], 'filled')
        self.assertEqual(len(self.ledger.get_summary()['trades']), 1)

    async def test_binding_failure_returns_fill_with_explicit_audit_failure(self):
        from types import SimpleNamespace
        from unittest.mock import AsyncMock, patch
        executor = SimpleNamespace(get_usdt_balance=AsyncMock(return_value=1000.), execute_market_buy=AsyncMock(return_value=dict(order_id='order-a', filled_qty=2., avg_price=58.26, cost_usdt=116.52)), close=AsyncMock())
        req = self.buy_request(symbol='SOL', usdt_amount=116.52, confirmed=True)
        with patch.object(self.server, 'TradeLedger', return_value=self.ledger), patch.object(self.server, 'SpotTestnetExecutor', return_value=executor), patch.object(self.server, '_risk_manager', self.manager), patch.object(self.ledger, 'record_buy', side_effect=sqlite3.OperationalError('mock disk issue')):
            result = await self.server.execute_testnet_buy(req)
        self.assertEqual(result['entry_audit_status'], 'binding_failed')
        self.assertEqual(result['order_id'], 'order-a')

    async def test_fill_survives_guard_failure_and_only_protection_is_retried(self):
        from unittest.mock import AsyncMock, Mock, patch
        from fastapi import HTTPException
        from execution.risk_manager import AdvancedRiskManager
        manager = AdvancedRiskManager.__new__(AdvancedRiskManager)
        manager._evaluation_lock = asyncio.Lock()
        manager.positions = {}
        manager.guard_enabled = True
        manager.ensure_started = Mock()
        manager._save_state = Mock(side_effect=[False, True])
        executor = AsyncMock()
        executor.get_usdt_balance.return_value = 1000.
        executor.execute_market_buy.return_value = dict(
            order_id="A", filled_qty=.2, avg_price=100., cost_usdt=20., status="filled")
        req = self.buy_request(symbol="BTC", usdt_amount=20, confirmed=True,
            protection=dict(reference_entry=100, stop_loss=95, take_profit_1=110))
        with patch.object(self.server, "TradeLedger", return_value=self.ledger), \
             patch.object(self.server, "_risk_manager", manager), \
             patch.object(self.server, "SpotTestnetExecutor", return_value=executor):
            result = await self.server.execute_testnet_buy(req)
            self.assertEqual(result["status"], "filled")
            self.assertEqual(result["protection_status"], "reconciliation_required")
            self.assertFalse(manager.positions)
            alert, = TradeLedger(self.ledger.db_path).guard_alerts()
            self.assertEqual(alert["order_id"], "A")
            with self.assertRaises(HTTPException):
                await self.server.execute_testnet_buy(req)
            executor.execute_market_buy.assert_awaited_once()
            await self.server.register_guarded_position(self.server.GuardRegisterRequest(
                symbol="BTC", entry_audit_id=result["entry_audit_id"], order_id="A",
                quantity=.2, entry_price=100, stop_loss=95, take_profit_1=110))
            self.assertFalse(self.ledger.guard_alerts())
            self.assertIn("BTC/USDT", manager.positions)

    async def test_order_timeout_retains_reservation(self):
        from unittest.mock import AsyncMock, patch
        from types import SimpleNamespace
        from fastapi import HTTPException
        executor = AsyncMock()
        executor.buy_submitted = True
        executor.execute_market_buy.side_effect = TimeoutError()
        executor.get_usdt_balance.return_value = 1000.
        req = self.buy_request(symbol="BTC", usdt_amount=20, confirmed=True)
        with patch.object(self.server, "TradeLedger", return_value=self.ledger), \
             patch.object(self.server, "_risk_manager", self.manager), \
             patch.object(self.server, "SpotTestnetExecutor", return_value=executor):
            for _ in range(2):
                with self.assertRaises(HTTPException):
                    await self.server.execute_testnet_buy(req)
            executor.execute_market_buy.assert_awaited_once()
            self.assertEqual(self.ledger.guard_alerts()[0]["reason"], "reconciliation_required")
