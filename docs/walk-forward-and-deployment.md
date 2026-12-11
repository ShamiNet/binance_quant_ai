# Walk-Forward and authenticated deployment

## Independent validation

`POST /backtest/walk-forward` accepts a Spot symbol, timeframe, candle count, initial capital and trade amount. Optional window settings are `train_bars`, `validation_bars`, `test_bars`, `embargo`, `horizon` and `max_folds`.

The default initial history is 555 bars, validation is 125 bars, each test is 125 bars, embargo is 24 bars and the label horizon is twelve bars. At least two complete test folds are required.

Each fold trains a fresh LightGBM classifier. Labels are created inside that fold's fitting history, so their future horizon cannot cross the fitting boundary. A separate earlier validation segment selects ATR multipliers and the probability threshold. The test segment does not influence that choice. Test folds are disjoint, capital is carried forward, and positions are liquidated at fold boundaries.

The endpoint evaluates an explicitly named fresh baseline, not the persisted production ensemble. Its probabilities are uncalibrated. A valid chronological experiment does not guarantee profitability or validate an unrelated production model.

The Flutter backtest tab includes a separate Walk-Forward panel showing fold boundaries, selected parameters, aggregate costs, equity, drawdown and bar-equity Sharpe.

## Model audit

`GET /ai/models/audit` reports feature compatibility, thresholds, hashes and provenance status. Existing artifacts have no trustworthy training dates and remain `legacy_unverified`. Their serialization migration preserves calibration and has been checked against the original cloud predictions and against Windows loading.

Future ensemble artifacts include real train/test boundaries, feature schema fingerprint and library versions. Pooled-symbol validation purges by timestamps rather than row counts. XGBoost uses JSON-backed model persistence inside its calibration wrapper.

## Access control

Every API path except passive `/health` requires `Authorization: Bearer <execution-token>`. This includes account reads, trading, guard mutations, training, scanner actions, strategy reads and backtests. Responses to authenticated requests use `Cache-Control: no-store`.

Strategy approval additionally requires its separate admin token. Credentials are set in the backend `.env` as `QUANT_API_TOKEN` and `STRATEGY_ADMIN_TOKEN`. Missing configuration fails closed. Never place tokens in URLs or compiled Flutter defines.

The Windows executable loads both application credentials before the dashboard starts, using a native MethodChannel and CurrentUser DPAPI. The protected store is `%LOCALAPPDATA%/BinanceQuant/client.dpapi`, restricted to the Windows user and SYSTEM. No launcher or environment credentials are required for direct execution. Missing, invalid or undecryptable credentials fail closed; the access dialog supports a session-only override. `start_secure.ps1` is retained as a legacy launcher. Protected credential files are excluded from Git.

The main launcher defaults to the cloud deployment. `start_platform.ps1 -LocalBackend` explicitly loads the local backend tokens and loopback URL; configure its local `.env` first.

## Deployment

Run the backend `deploy.ps1` with `-Package` pointing at the tested release archive. It validates archive paths, uploads the source/model manifest, installs the payload and preserves state. Client credential transfer is disabled by default; `-ConfigureClientCredentials` is a separate explicit authorization to transfer and encrypt the two application tokens without displaying them.

The service binds to loopback. HTTPS uses `https://irtiqaa.freemyip.com/quant`; the dedicated Nginx location leaves existing application routes unchanged and rejects plain HTTP. Source, tests, Windows UI source and models are mirrored by SHA-256. Exchange credentials, databases, guarded positions, logs, environments and build caches are excluded.

The installer backs up every replaced file and relevant configuration to a private per-attempt directory. If local or public checks fail, it restores the prior files and configuration. It never restores an old portfolio snapshot over newer runtime state.

The local model set before synchronization is retained in the local release backup. Selection of the cloud reference preserves operational continuity and is not a claim that those models outperform the former local versions.

## Checks

The release is verified using backend unit and authenticated ASGI tests, real fresh-model validation on controlled data, Flutter tests and analysis, model prediction roundtrips on both operating systems, unauthorized live requests with invalid order bodies, trusted HTTPS and file-hash parity. These checks do not submit exchange orders.

## Scheduled candidate training

See [automatic-training.md](automatic-training.md) for scheduling, prospective validation, resource limits, status and rollback.
