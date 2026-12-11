import os
import unittest
from unittest.mock import patch
from fastapi import FastAPI
from api.authentication import ApiAuthentication
from api.swing_routes import router
from asgi_client import request


class SwingRoutesTests(unittest.IsolatedAsyncioTestCase):
    async def test_research_requires_auth_and_rejects_derivative_symbols(self):
        app = FastAPI()
        app.add_middleware(ApiAuthentication)
        app.include_router(router)
        token = 'fixture-token-' * 4
        with patch.dict(os.environ, {'QUANT_API_TOKEN': token}):
            status, _ = await request(app, 'POST', '/analysis/spot-swing', {'symbol': 'BTC/USDT'})
            self.assertEqual(status, 401)
            status, _ = await request(app, 'POST', '/analysis/spot-swing',
                                      {'symbol': 'BTC/USDT:USDT'}, api_token=token)
            self.assertEqual(status, 422)
