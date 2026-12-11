"""Expanding training with independent selection and disjoint test windows."""
from dataclasses import dataclass


@dataclass(frozen=True)
class WalkForwardSpec:
    train_bars: int = 555
    validation_bars: int = 125
    test_bars: int = 125
    embargo: int = 24
    horizon: int = 12
    max_folds: int = 5
    initial_capital: float = 1050.
    trade_amount_usdt: float = 250.
    slippage_bps: float = 5.

    def __post_init__(self):
        if self.embargo < self.horizon or self.horizon < 1:
            raise ValueError('Embargo must cover the label horizon.')
        if self.validation_bars < 55 or self.test_bars < 25 or not 1 <= self.max_folds <= 8:
            raise ValueError('Invalid validation, test or fold limit.')
        if self.train_bars - self.validation_bars - self.embargo < 305:
            raise ValueError('Not enough independent fitting history.')


@dataclass(frozen=True)
class Fold:
    fit_end: int
    validation_start: int
    validation_end: int
    test_start: int
    test_end: int


def plan_folds(total_bars, spec):
    result = []
    end = spec.train_bars
    while len(result) < spec.max_folds:
        validation_start = end - spec.validation_bars
        test_start = end + spec.embargo
        test_end = test_start + spec.test_bars
        if test_end > total_bars:
            break
        result.append(Fold(validation_start - spec.embargo, validation_start, end,
                           test_start, test_end))
        end += spec.test_bars
    if len(result) < 2:
        raise ValueError('At least two complete chronological test folds are required.')
    return result
