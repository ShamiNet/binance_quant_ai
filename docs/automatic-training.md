# Automatic candidate training

The server timer runs independently of the Windows client. Eligibility intervals are six hours for 1m, twelve hours for 5m, one day for 15m, three days for 1h, seven days for 4h and thirty days for 1d. Seconds reuse the 1m model. One pending candidate per timeframe may delay its next training cycle.

Candidates train into isolated directories. Both the incumbent and candidate are frozen by hash. Training preserves the incumbent target horizon. Evaluation begins after training, on a fixed future window four horizons long; labels must mature for another horizon before a decision. Long timeframes therefore require weeks of prospective data. No production model is replaced immediately after training.

Promotion requires sufficient timestamp and class coverage, improved ROC AUC, AP and Brier, adequate selected-signal precision, and a negative upper quantile of paired Brier loss differences from moving timestamp-block resampling. Blocks are at least the label horizon. This is limited predictive evidence, not proof of trading profitability. Insufficient bullish coverage can conservatively reject an otherwise useful model. Failed candidates keep the incumbent.

Manual and scheduled trainers share a process-level file lock. Artifacts and scheduler state use atomic replacement. Accepted decisions are journaled before promotion and recovered after interruption. Retention protects pending and rollback artifacts while keeping the two most recent generated run directories per timeframe. Transient evaluation failures have bounded retries.

The service uses a single thread per estimator, half a CPU core, a memory limit of two GiB and a forty-five-minute timeout. Public Binance market candles are fetched without account credentials. There are no order submissions or Telegram scanner actions.

Install the provided service and timer after testing and backing up the current source:

```sh
systemctl enable --now quant-auto-training.timer
```

Run these from the backend directory:

```sh
.venv/bin/python -m ai.auto_training --status
.venv/bin/python -m ai.auto_training --rollback 1h
```

Rollback verifies that the active model still matches the promoted candidate and that the frozen previous model has not changed. A subsequent manual replacement prevents rollback from overwriting it.

`GET /ai/auto-training/status` exposes intervals and persisted phases through the existing authenticated API. Never put tokens in URLs. Runtime state, models, logs, credentials and deployment backups stay out of Git.
