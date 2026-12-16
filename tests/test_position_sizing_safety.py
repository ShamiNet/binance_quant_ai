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


    def test_guard_rejects_nonfinite_before_persistence(self):
        from unittest.mock import MagicMock
        manager = AdvancedRiskManager.__new__(AdvancedRiskManager)
        manager.positions = {}
        manager._save_state = MagicMock()
        for field in ("quantity", "entry_price", "stop_loss", "take_profit_1",
                      "take_profit_2", "trailing_stop_pct"):
            values = dict(symbol="BTC/USDT", quantity=1., entry_price=100.,
                          stop_loss=95., take_profit_1=110., take_profit_2=115.,
                          trailing_stop_pct=1.2)
            values[field] = float("nan")
            with self.subTest(field=field), self.assertRaises(ValueError):
                manager.register_position(**values)
        self.assertEqual(manager.positions, {})
        manager._save_state.assert_not_called()


    def test_guard_rejects_invalid_price_order(self):
        from unittest.mock import MagicMock
        manager = AdvancedRiskManager.__new__(AdvancedRiskManager)
        manager.positions = {}
        manager._save_state = MagicMock()
        for changes in ({"stop_loss": 100.}, {"stop_loss": 0.},
                        {"take_profit_1": 99.}, {"take_profit_2": 110.},
                        {"stop_loss": 99.999999999}):
            values = dict(symbol="BTC/USDT", quantity=1., entry_price=100.,
                          stop_loss=95., take_profit_1=110., take_profit_2=115.)
            values.update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                manager.register_position(**values)
        self.assertEqual(manager.positions, {})
        manager._save_state.assert_not_called()


    def test_guard_registration_rolls_back_on_save_failure(self):
        from unittest.mock import MagicMock
        manager = AdvancedRiskManager.__new__(AdvancedRiskManager)
        manager.positions = {}
        manager._save_state = MagicMock(return_value=False)
        with self.assertRaises(RuntimeError):
            manager.register_position("BTC/USDT", 1., 100., 95., 110., 115.)
        self.assertEqual(manager.positions, {})
        manager._save_state.assert_called_once()


    def test_estimated_break_even_covers_assumed_costs(self):
        for entry in (0.01, 100., 100000.):
            stop = AdvancedRiskManager._estimated_break_even(entry)
            self.assertGreater(stop, entry * 1.0015)
            self.assertGreaterEqual(stop * (1 - 0.0005) * (1 - 0.001) + 1e-12,
                                    entry * (1 + 0.001))

    def test_round_trip_costs_count_towards_both_limits(self):
        for stop in (94., 99.):
            size = self.size(stop=stop)
            q = size["recommended_quantity"]
            spend = q * 100 * 1.0005 * 1.001
            loss = spend - q * stop * .9995 * .999
            self.assertLessEqual(spend, 25.)
            self.assertLessEqual(loss, 1.5)
            self.assertAlmostEqual(size["actual_risk_usdt"], loss)
