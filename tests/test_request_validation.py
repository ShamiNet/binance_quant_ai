import unittest
from pydantic import ValidationError
from api.backtest_routes import PortfolioBacktestRequest, OptimizeRequest


class RequestValidationTests(unittest.TestCase):
    def test_derivative_symbol_is_not_accepted_by_spot_backtest(self):
        with self.assertRaises(ValidationError):
            PortfolioBacktestRequest(symbols=['BTC/USDT:USDT'])
        with self.assertRaises(ValidationError):
            OptimizeRequest(symbol='BTC/USDT:USDT')

    def test_nonfinite_capital_and_out_of_range_confidence_are_rejected(self):
        for values in [dict(initial_capital=float('inf')), dict(min_ai_confidence=-1.),
                       dict(min_ai_confidence=101.)]:
            with self.subTest(values=values), self.assertRaises(ValidationError):
                PortfolioBacktestRequest(**values)
