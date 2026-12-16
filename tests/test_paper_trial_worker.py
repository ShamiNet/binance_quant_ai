import copy
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from api import paper_trial_routes as routes
from execution.paper_trial import PaperTrial


class PaperWorkerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.trial = PaperTrial(Path(self.tmp.name) / 'trial.db')
        self.client = MagicMock()
        self.client.close = AsyncMock()
        self.client.exchange.load_markets = AsyncMock()
        self.client.exchange.fetch_order_book = AsyncMock(return_value={
            'bids': [[99.99, 2]], 'asks': [[100., 2]]})
        self.client.exchange.markets = {symbol: dict(active=True, spot=True,
            limits={'cost': {'min': 5}}) for symbol in self.trial.symbols}
        self.client.exchange.amount_to_precision.side_effect = lambda symbol, quantity: f'{quantity:.6f}'
        self.inspector = MagicMock()
        self.inspector.inspect = AsyncMock(side_effect=self.report)

    async def report(self, symbol, timeframe):
        return dict(symbol=symbol, signal='BUY', model_loaded=True,
            trade_advisory={'action': 'BUY_NOW', 'target_price': 100.},
            expert_filters={'anti_top_blocked': False,
                'mtf_consensus': {'complete': True, 'mtf_consensus_pct': 65.}},
            candles=[{'timestamp': datetime.now(timezone.utc).timestamp() * 1e3 - 16 * 60 * 1e3}],
            entry_price=100., stop_loss=98., take_profit_1=104., take_profit_2=106.,
            ai_confidence=75., ai_threshold=65.)

    async def cycle(self):
        with patch.object(routes, 'engine', return_value=self.trial), \
             patch.object(routes, 'BinanceDataClient', return_value=self.client), \
             patch.object(routes, 'CoinInspector', return_value=self.inspector), \
             patch.object(routes, 'TelegramNotifier') as notifier:
            await routes.cycle()
            notifier.assert_not_called()

    async def test_disabled_worker_does_not_fetch_or_notify(self):
        await self.cycle()
        self.client.exchange.load_markets.assert_not_awaited()

    async def test_worker_updates_all_pairs_and_opens_only_one_virtual_position(self):
        self.trial.configure(True, True, False)
        await self.cycle()
        self.assertEqual(len(self.trial.state['candidates']), 3)
        self.assertIsNotNone(self.trial.state['position'])
        self.assertEqual(len([e for e in self.trial.state['events'] if e['kind'] == 'opened']), 1)
        self.client.close.assert_awaited_once()

    async def test_disabling_while_analysis_in_flight_prevents_entry(self):
        self.trial.configure(True, True, False)
        async def disable_during_report(symbol, timeframe):
            self.trial.configure(False, False, False)
            return await self.report(symbol, timeframe)
        self.inspector.inspect.side_effect = disable_during_report
        await self.cycle()
        self.assertIsNone(self.trial.state['position'])

    async def test_failed_market_data_cannot_open_position(self):
        self.trial.configure(True, True, False)
        self.client.exchange.fetch_order_book.side_effect = RuntimeError('mock timeout')
        await self.cycle()
        self.assertIsNone(self.trial.state['position'])
        self.assertTrue(all(c['status'] == 'error' for c in self.trial.state['candidates'].values()))

    async def test_worker_blocks_entry_when_mtf_incomplete(self):
        self.trial.configure(True, True, False)
        async def incomplete_report(symbol, timeframe):
            report = await self.report(symbol, timeframe)
            report['expert_filters']['mtf_consensus']['complete'] = False
            return report
        self.inspector.inspect.side_effect = incomplete_report
        await self.cycle()
        self.assertEqual(len(self.trial.state['candidates']), 3)
        self.assertIsNone(self.trial.state['position'])
        self.assertFalse(any(e['kind'] == 'opened' for e in self.trial.state['events']))
