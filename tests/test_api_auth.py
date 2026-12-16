import os
import unittest
from unittest.mock import patch
from fastapi import FastAPI
from asgi_client import request


class ApiAuthTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        from api.authentication import ApiAuthentication
        self.app = FastAPI()
        self.app.add_middleware(ApiAuthentication)
        self.effects = []

        async def handler():
            self.effects.append('executed')
            return {'ok': True}

        for path in ['/testnet/execute-buy', '/testnet/execute-sell', '/risk/guard/register',
                     '/risk/guard/toggle', '/ai/train', '/scanner/run', '/backtest/walk-forward',
                     '/testnet/balance', '/testnet/trades', '/risk/guard/BTC/USDT',
                     '/reports/pnl', '/monitoring/status', '/risk/guard/reconcile-sell', '/testnet/reconcile-buy',
                     '/testnet/reconcile-sell']:
            self.app.add_api_route(path, handler, methods=['GET', 'POST', 'DELETE'])
        self.app.add_api_route('/health', lambda: {'status': 'ok'})
        self.secret = 'execution-secret-' * 3
        env = patch.dict(os.environ, {'QUANT_API_TOKEN': self.secret})
        env.start()
        self.addCleanup(env.stop)

    async def test_every_sensitive_method_is_denied_before_effects(self):
        for method, path in [('POST', '/testnet/execute-buy'), ('POST', '/testnet/execute-sell'),
                             ('POST', '/risk/guard/register'), ('POST', '/risk/guard/toggle'),
                             ('DELETE', '/risk/guard/BTC/USDT'), ('POST', '/ai/train'),
                             ('POST', '/scanner/run'), ('POST', '/backtest/walk-forward'),
                             ('GET', '/testnet/balance'), ('GET', '/testnet/trades'),
                             ('GET', '/reports/pnl'), ('GET', '/monitoring/status'),
                             ('POST', '/risk/guard/reconcile-sell'), ('POST', '/testnet/reconcile-buy'),
                             ('POST', '/testnet/reconcile-sell')]:
            status, _ = await request(self.app, method, path)
            self.assertEqual(status, 401, (method, path))
        self.assertEqual(self.effects, [])

    async def test_valid_bearer_is_allowed_but_wrong_token_is_not(self):
        status, _ = await request(self.app, 'POST', '/testnet/execute-buy', api_token='wrong')
        self.assertEqual(status, 401)
        status, _ = await request(self.app, 'GET', '/testnet/balance', api_token=self.secret)
        self.assertEqual(status, 20 * 10)
        self.assertEqual(self.effects, ['executed'])

    async def test_missing_server_secret_fails_closed_but_health_is_passive(self):
        with patch.dict(os.environ, {'QUANT_API_TOKEN': ''}):
            status, _ = await request(self.app, 'POST', '/ai/train')
            self.assertEqual(status, 503)
            status, _ = await request(self.app, 'GET', '/health')
            self.assertEqual(status, 20 * 10)
        self.assertEqual(self.effects, [])
