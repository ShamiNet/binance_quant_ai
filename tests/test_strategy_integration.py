import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, AsyncMock
import numpy as np
import pandas as pd
from analysis.scanner import SpotMarketScanner
from analysis.coin_inspector import CoinInspector
from strategy.parameters import StrategyParams
from storage.strategy_store import StrategyStore
from test_foundation import candles


class StrategyIntegrationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = StrategyStore(Path(temp.name) / 'strategies.db')
        resolver = patch('strategy.resolver.strategy_store', return_value=self.store)
        resolver.start()
        self.addCleanup(resolver.stop)
        self.scanner = SpotMarketScanner(client=None, predictor=SimpleNamespace(
            is_ready=True, predict_probability=lambda *a, **k: 90.))
        self.scanner.expert_filters = SimpleNamespace(
            evaluate_anti_top=lambda **kw: {'blocked': False},
            classify_market_regime=lambda df: {'label_ar': 'trend'})

    def approve(self, **changes):
        values = dict(symbol='btc', timeframe='1h', min_ai_confidence=56., sl_mult=1.7, tp_mult=2.8)
        self.store.save(StrategyParams(**(values | changes)), expected_revision=0)

    def test_scanner_uses_approved_atr_and_revision(self):
        self.approve()
        frame = candles()
        frame['ema_' + str(2 * 10 ** 2)] = 94.
        with patch('analysis.scanner.add_technical_indicators', return_value=frame):
            signal = self.scanner.evaluate_dataframe('BTC/USDT', '1h', frame)
        self.assertAlmostEqual(signal.stop_loss, 97.6)
        self.assertAlmostEqual(signal.take_profit_1, 106.6)
        self.assertEqual(signal.strategy_revision, 1)

    def test_scanner_rejects_below_approved_confidence(self):
        self.approve(min_ai_confidence=75.)
        self.scanner.predictor = SimpleNamespace(is_ready=True, predict_probability=lambda *a, **k: 60.)
        frame = candles()
        frame['ema_' + str(2 * 10 ** 2)] = 94.
        with patch('analysis.scanner.add_technical_indicators', return_value=frame):
            self.assertIsNone(self.scanner.evaluate_dataframe('BTC/USDT', '1h', frame))

    async def test_inspector_uses_current_predictor_contract(self):
        predictor = SimpleNamespace(timeframe='1h', is_ready=True,
                                    predict_batch_probabilities=lambda df: np.full(len(df), 75.))
        inspector = CoinInspector(predictor=predictor)
        frame = candles()
        frame['volume'] = 50.
        frame['timestamp'] = frame.index.astype('int64') // 10 ** 6
        frame = inspector._add_indicators(frame.reset_index(drop=True))
        probabilities = await inspector._compute_ai_probs(frame, 'BTC/USDT', '1h')
        self.assertAlmostEqual(probabilities[-1], 0.75)

    async def test_inspector_response_exposes_approved_parameters(self):
        self.approve()
        predictor = SimpleNamespace(timeframe='1h', is_ready=True,
                                    optimal_threshold_pct=42.,
                                    predict_batch_probabilities=lambda df: np.full(len(df), 75.))
        inspector = CoinInspector(predictor=predictor)
        frame = candles()
        frame['volume'] = 50.
        frame['timestamp'] = frame.index.astype('int64') // 10 ** 6
        raw = frame.reset_index(drop=True)
        technical = inspector._add_indicators(raw)
        with patch.object(inspector, '_fetch_ohlcv_df', AsyncMock(return_value=raw)), \
             patch.object(inspector, '_fetch_mtf_frames', AsyncMock(return_value={'1h': technical})), \
             patch.object(inspector, '_fetch_order_book_safe', AsyncMock(return_value={'bids': [], 'asks': []})):
            result = await inspector.inspect('btc', '1h')
        self.assertEqual(result['strategy_revision'], 1)
        self.assertEqual(result['ai_threshold'], 56.)
        self.assertTrue(result['model_loaded'])
        self.assertEqual(result['backtest']['validation_mode'], 'diagnostic_only')

    def test_inspector_indicators_do_not_backfill_from_future(self):
        inspector = CoinInspector()
        frame = candles(55).reset_index(drop=True)
        frame['volume'] = np.arange(len(frame)) + 1.
        frame.loc[10:, 'high'] = 111.
        early = inspector._add_indicators(frame.iloc[:5])
        full = inspector._add_indicators(frame)
        pd.testing.assert_series_equal(early['atr'], full['atr'].iloc[:5])
        pd.testing.assert_series_equal(early['vol_ratio'], full['vol_ratio'].iloc[:5])
