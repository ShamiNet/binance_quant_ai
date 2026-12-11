import os
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from fastapi import FastAPI
from api.authentication import ApiAuthentication
from api.walk_forward_routes import router
from asgi_client import request


class HistoryClient:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def fetch_extended_ohlcv(self, **kwargs):
        t = np.arange(1050)
        price = 101. + np.sin(t / 9.) * 8. + t / 250.
        return pd.DataFrame(dict(open=price, close=price + np.sin(t) / 5.,
                                 high=price + 1.5, low=price - 1.5, volume=55. + t % 17),
                            index=pd.date_range('2026-10-11', periods=len(t), freq='h', tz='UTC'))


class WalkForwardApiTests(unittest.IsolatedAsyncioTestCase):
    async def test_authenticated_request_runs_fresh_models_without_production_artifacts(self):
        app = FastAPI()
        app.add_middleware(ApiAuthentication)
        app.include_router(router)
        token = 'walk-forward-test-' * 3
        with patch.dict(os.environ, {'QUANT_API_TOKEN': token}), \
             patch('api.walk_forward_routes.BinanceDataClient', return_value=HistoryClient()), \
             patch('api.backtest_routes.SpotAIPredictor', side_effect=AssertionError('Persisted model accessed')):
            status, result = await request(app, 'POST', '/backtest/walk-forward',
                dict(symbol='btc', timeframe='1h', candles=1050, max_folds=2,
                     initial_capital=1050., trade_amount_usdt=250.), api_token=token)
        self.assertEqual(status, 20 * 10, result)
        self.assertEqual(result['tested_folds'], 2)
        self.assertEqual(result['model_family'], 'fresh_lightgbm')
        for fold in result['folds']:
            self.assertLess(pd.Timestamp(fold['label_data_end']), pd.Timestamp(fold['validation_start']))
            self.assertLess(pd.Timestamp(fold['validation_end']), pd.Timestamp(fold['test_start']))
