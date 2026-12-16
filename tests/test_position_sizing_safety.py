import unittest
from execution.risk_manager import AdvancedRiskManager


class PositionSizingSafetyTests(unittest.TestCase):
    def size(self, balance=100, entry=100, stop=95, risk=1.5, allocation=25):
        manager = AdvancedRiskManager.__new__(AdvancedRiskManager)
        return manager.calculate_position_size("BTC/USDT", entry, stop, balance, risk, allocation)

    def test_allocation_below_minimum_is_rejected(self):
        with self.assertRaises(ValueError):
            self.size(balance=25)

    def test_risk_below_minimum_is_rejected(self):
        with self.assertRaises(ValueError):
            self.size(stop=50)

    def test_valid_size_respects_caps(self):
        result = self.size()
        self.assertLessEqual(result["recommended_quantity"] * 100, 25)
        self.assertLessEqual(result["recommended_quantity"] * 5, 1.5)

    def test_invalid_inputs_rejected(self):
        for kwargs in ({"balance": float("nan")}, {"entry": 0}, {"stop": 100},
                       {"stop": -1}, {"risk": 0}, {"allocation": 101},
                       {"balance": 0}, {"risk": float("inf")}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.size(**kwargs)
