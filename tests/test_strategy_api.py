import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from fastapi import FastAPI
from asgi_client import request


class StrategyApiTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        from api.strategy_routes import router, get_store
        from storage.strategy_store import StrategyStore
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        store = StrategyStore(Path(temp.name) / 'strategies.db')
        self.app = FastAPI()
        self.app.include_router(router)
        self.app.dependency_overrides[get_store] = lambda: store
        self.token = 'test-secret-' * 4
        env = patch.dict(os.environ, {'STRATEGY_ADMIN_TOKEN': self.token})
        env.start()
        self.addCleanup(env.stop)
        self.payload = dict(symbol='btc', timeframe='1h', min_ai_confidence=56.,
                            sl_mult=1.7, tp_mult=2.8, expected_revision=0)

    async def test_unconfigured_approval_fails_closed(self):
        with patch.dict(os.environ, {'STRATEGY_ADMIN_TOKEN': ''}):
            status, _ = await request(self.app, 'POST', '/strategy/params', self.payload)
        self.assertEqual(status, 503)

    async def test_wrong_token_cannot_write(self):
        status, _ = await request(self.app, 'POST', '/strategy/params', self.payload, 'wrong')
        self.assertEqual(status, 401)
        _, response = await request(self.app, 'GET', '/strategy/params', query='symbol=btc&timeframe=1h')
        self.assertIsNone(response['params'])

    async def test_approval_is_retrievable_and_stale_update_conflicts(self):
        status, response = await request(self.app, 'POST', '/strategy/params', self.payload, self.token)
        self.assertEqual(status, 20 * 10)
        self.assertEqual(response['params']['symbol'], 'BTC/USDT')
        _, loaded = await request(self.app, 'GET', '/strategy/params', query='symbol=btc&timeframe=1h')
        self.assertEqual(loaded['params']['revision'], 1)
        status, _ = await request(self.app, 'POST', '/strategy/params', self.payload, self.token)
        self.assertEqual(status, 409)

    async def test_invalid_key_and_payload_are_rejected(self):
        status, _ = await request(self.app, 'GET', '/strategy/params', query='symbol=btc&timeframe=7h')
        self.assertEqual(status, 422)
        status, _ = await request(self.app, 'POST', '/strategy/params',
                                  self.payload | {'sl_mult': -1.}, self.token)
        self.assertEqual(status, 422)
