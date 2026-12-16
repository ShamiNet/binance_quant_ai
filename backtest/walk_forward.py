"""Nested chronological selection followed by untouched test simulations."""
from ai.features import build_features
from ai.walk_forward_model import fit_fold_model
from ai.temporal_validation import validate_training_history
from backtest.walk_forward_plan import plan_folds
from backtest.selection import select_params, simulate_segment
from backtest.metrics import PERCENT, equity_metrics, profit_factor, performance_summary


def run_walk_forward(df, btc_df, symbol, timeframe, spec):
    validate_training_history(df, timeframe)
    if btc_df is not None:
        validate_training_history(btc_df, timeframe)
    folds = plan_folds(len(df), spec)
    features = build_features(df, btc_df=btc_df)
    if not features.index.equals(df.index):
        raise ValueError('Feature timestamps must preserve the input candle index.')
    capital, curve, trades, results = spec.initial_capital, [], [], []
    for number, fold in enumerate(folds, start=1):
        predictor, metadata = fit_fold_model(features.iloc[:fold.fit_end].copy(), spec.horizon)
        params, validation_trades = select_params(features, symbol, timeframe, predictor, fold, spec)
        report = simulate_segment(features, symbol, timeframe, predictor,
                                  fold.test_start, fold.test_end, capital, spec, params)
        results.append(dict(fold=number, **metadata,
                            validation_start=features.index[fold.validation_start].isoformat(),
                            validation_end=features.index[fold.validation_end - 1].isoformat(),
                            test_start=features.index[fold.test_start].isoformat(),
                            test_end=features.index[fold.test_end - 1].isoformat(),
                            selected_params=params, validation_trades=validation_trades,
                            initial_capital=capital, final_capital=report.final_capital,
                            net_profit_usdt=report.net_profit_usdt, total_trades=report.total_trades,
                            max_drawdown_pct=report.max_drawdown_pct))
        capital = report.final_capital
        curve.extend(report.equity_curve if not curve else report.equity_curve[1:])
        trades.extend(report.trades)
    drawdown, sharpe = equity_metrics(curve, timeframe)
    profit = capital - spec.initial_capital
    return dict(symbol=symbol, timeframe=timeframe, validation_mode='walk_forward',
                model_family='fresh_lightgbm', tested_folds=len(results), folds=results,
                initial_capital=spec.initial_capital, final_capital=capital,
                net_profit_usdt=round(profit, 2), net_profit_pct=round(profit / spec.initial_capital * PERCENT, 2),
                total_trades=len(trades), max_drawdown_pct=drawdown, sharpe_ratio=sharpe,
                profit_factor=profit_factor(trades), equity_curve=curve,
                performance_summary=performance_summary(trades, curve, timeframe),
                metric_basis='annualized_bar_equity', slippage_bps=spec.slippage_bps,
                unused_tail_bars=len(df) - folds[-1].test_end,
                position_policy='liquidate_at_fold_boundary',
                warning='Validates a fresh baseline, not the persisted production ensemble; probabilities are uncalibrated.')
