import importlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from fastapi import HTTPException


class BuySafetyTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        # Replace construction of runtime services; no startup or exchange calls are permitted.
        with patch('execution.risk_manager.AdvancedRiskManager', return_value=SimpleNamespace()), \
             patch('notifications.telegram_bot_handler.InteractiveTelegramBot', return_value=SimpleNamespace()):
            self.server = importlib.import_module('api.server')

    async def test_buy_rejected_before_order_when_active_guard_exists(self):
        manager = SimpleNamespace(positions={'BTC/USDT': {'status': 'ACTIVE'}})
        with patch.object(self.server, '_risk_manager', manager), \
             patch.object(self.server, 'SpotTestnetExecutor', side_effect=AssertionError('Order path reached')):
            with self.assertRaises(HTTPException) as error:
                await self.server.execute_testnet_buy(self.server.ExecuteBuyRequest(
                    symbol='btc', usdt_amount=101., confirmed=True,
                    protection=dict(reference_entry=100, stop_loss=95, take_profit_1=110)))
        self.assertEqual(error.exception.status_code, 409)

    async def test_public_health_does_not_start_the_guard(self):
        manager = SimpleNamespace(ensure_started=lambda: (_ for _ in ()).throw(
            AssertionError('Health started a side effect')))
        with patch.object(self.server, '_risk_manager', manager):
            result = await self.server.health_check()
        self.assertEqual(result['status'], 'ok')

    async def test_real_app_denies_an_order_before_request_validation(self):
        from asgi_client import request
        import os
        with patch.dict(os.environ, {'QUANT_API_TOKEN': 'execution-' * 5}):
            status, _ = await request(self.server.app, 'POST', '/testnet/execute-buy', {})
        self.assertEqual(status, 401)
