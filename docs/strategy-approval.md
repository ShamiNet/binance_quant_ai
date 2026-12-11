# Approved Spot strategy parameters

## Runtime configuration

- Set `STRATEGY_ADMIN_TOKEN` on the backend to a random secret of at least 32 characters. Keep it outside source control. The existing settings loader reads the project `.env` file.
- Restart the backend after configuring the token. Approval is disabled when it is absent or too short.
- Build or run Flutter with `--dart-define=QUANT_API_URL=<backend-url>` using HTTPS for remote servers. Loopback HTTP is supported for local development or an SSH tunnel.
- The approval dialog requests the token for that action only. It is not saved in application settings. Redirects are disabled for strategy requests.

## Workflow

Optimize a symbol and timeframe, inspect the candidate, then choose the separate strategy approval action. The existing apply action changes the backtest inputs only.

The dialog shows the exact symbol, timeframe, ATR multipliers, confidence percentage and current revision. Confirmation creates a new revision. A stale revision returns a conflict and requires reloading before retrying.

`GET /strategy/params?symbol=BTC%2FUSDT&timeframe=1h` returns `params: null` when there is no approval. `POST /strategy/params` requires `X-Strategy-Token` and these fields:

```json
{
  "symbol": "BTC/USDT",
  "timeframe": "1h",
  "min_ai_confidence": 56,
  "sl_mult": 1.7,
  "tp_mult": 2.8,
  "expected_revision": 0
}
```

`GET /strategy/params/history` accepts the same query parameters and returns the latest revisions. A rollback is a new approval using the old values and the current expected revision.

Storage is `storage/strategy_params.db`. Include this file in application data backups. Never replace it with a deployment source snapshot.

## Protection semantics

Approved values apply to new scanner and inspection evaluations for that symbol/timeframe. Without an approval, existing caller defaults remain in effect. An approved strategy requires an available AI model in the scanner.

Signals carry a strategy revision. The Flutter buy flow carries it into newly registered guard state. Active guard levels are not recomputed after an approval, and an active guard cannot be silently overwritten. Additional buys for a symbol with an active guard are rejected before sending an order; adding to active positions needs a separate quantity-management design.

The guard registration and exchange purchase are still separate requests. A network failure between them needs reconciliation; this change does not make them an atomic exchange transaction.

## Backtest interpretation

Entry uses the prior bar's signal. Protection is checked on the entry bar, an ambiguous stop/target bar uses the stop, and an exited position cannot reenter at that bar's earlier opening price.

Entry and exit fees remain one tenth of a percent each. Slippage defaults to five basis points per side and is configurable through `slippage_bps`. Unclosed candles are excluded. Equity uses full timestamps and floating valuation; unavailable symbol allocations remain cash.

Sharpe is calculated from annualized bar-equity returns. This differs from the earlier trade-return statistic. Profit factor is calculated from pooled trade PnL, retaining the existing finite display convention for a no-loss sample.

Optimization remains in-sample, and model training provenance has not been verified. This release adds no Walk-Forward validation, model retraining or production trading activation. The inspector's chart summary is diagnostic, not the canonical backtest engine.

## Verification

Backend, from the project with its virtual environment activated:

```powershell
python -B -m unittest discover -s tests -v
```

Flutter, from the UI project:

```powershell
flutter test --no-pub
flutter analyze --no-pub
```

Existing non-strategy trading endpoints retain their previous authentication behavior. Deployment still requires reviewing those endpoints and the server's transport configuration.
