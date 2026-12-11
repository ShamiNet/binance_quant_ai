"""Strategy choices are scored on the validation segment only."""
from itertools import product
from backtest.engine import SpotBacktestEngine


def simulate_segment(features, symbol, timeframe, predictor, start, end, capital, spec, params):
    context = features.iloc[start - int(2e2):end].copy()
    engine = SpotBacktestEngine(initial_capital=capital,
                                trade_amount_usdt=min(spec.trade_amount_usdt, capital),
                                slippage_bps=spec.slippage_bps)
    return engine.run(symbol, timeframe, context, predictor=predictor,
                      prepared_features=context, **params)


def select_params(features, symbol, timeframe, predictor, fold, spec):
    best = None
    for confidence, stop, target in product((38., 44., 50., 56.), (1.3, 1.7, 2.1), (2.2, 2.8, 3.5)):
        params = dict(min_ai_confidence=confidence, sl_mult=stop, tp_mult=target)
        report = simulate_segment(features, symbol, timeframe, predictor,
                                  fold.validation_start, fold.validation_end,
                                  spec.initial_capital, spec, params)
        score = (report.sharpe_ratio, report.net_profit_usdt, -report.max_drawdown_pct)
        if best is None or score > best[0]:
            best = (score, params, report.total_trades)
    return best[1], best[2]
