import tempfile
import unittest
from pathlib import Path
from execution.risk_manager import AdvancedRiskManager


class GuardSnapshotTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.manager = AdvancedRiskManager(str(Path(temp.name) / 'guard.json'))
        self.position = dict(symbol='btc', quantity=1., entry_price=101.,
                             stop_loss=97.6, take_profit_1=106.6)

    def test_existing_active_protection_is_not_silently_reset(self):
        self.manager.register_position(**self.position)
        with self.assertRaises(ValueError):
            self.manager.register_position(**(self.position | {'stop_loss': 95.}))
        self.assertEqual(self.manager.positions['BTC/USDT']['stop_loss'], 97.6)

    def test_strategy_revision_is_preserved_in_guard_state(self):
        record = self.manager.register_position(**self.position, timeframe='1h', strategy_revision=3)
        reopened = AdvancedRiskManager(str(self.manager.storage_file))
        self.assertEqual(record['strategy_revision'], 3)
        self.assertEqual(reopened.positions['BTC/USDT']['timeframe'], '1h')
