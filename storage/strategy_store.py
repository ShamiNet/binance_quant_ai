"""Atomic, append-only approvals with optimistic concurrency control."""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from strategy.parameters import StrategyParams, normalize_symbol


class RevisionConflict(ValueError):
    pass


class StrategyStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute('''CREATE TABLE IF NOT EXISTS strategy_approvals (
                symbol TEXT NOT NULL, timeframe TEXT NOT NULL, revision INTEGER NOT NULL,
                payload TEXT NOT NULL, approved_at TEXT NOT NULL,
                PRIMARY KEY (symbol, timeframe, revision))''')

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(self.path, timeout=15.)
        try:
            with db:
                yield db
        finally:
            db.close()

    def get(self, symbol, timeframe):
        rows = self.history(symbol, timeframe, limit=1)
        return rows[0] if rows else None

    def history(self, symbol, timeframe, limit=25):
        with self._connect() as db:
            rows = db.execute('''SELECT payload, revision, approved_at FROM strategy_approvals
                WHERE symbol=? AND timeframe=? ORDER BY revision DESC LIMIT ?''',
                              (normalize_symbol(symbol), timeframe, limit)).fetchall()
        return [json.loads(payload) | dict(revision=revision, approved_at=stamp, source='approved')
                for payload, revision, stamp in rows]

    def save(self, params: StrategyParams, expected_revision: int):
        payload = StrategyParams.model_validate(params.model_dump(include=set(StrategyParams.model_fields)))
        symbol, timeframe = payload.symbol, payload.timeframe
        stamp = datetime.now(timezone.utc).isoformat()
        with self._connect() as db:
            db.execute('BEGIN IMMEDIATE')
            revision = db.execute('''SELECT COALESCE(MAX(revision), 0) FROM strategy_approvals
                WHERE symbol=? AND timeframe=?''', (symbol, timeframe)).fetchone()[0]
            if revision != expected_revision:
                raise RevisionConflict('Strategy changed; reload before approving again.')
            revision += 1
            db.execute('INSERT INTO strategy_approvals VALUES (?, ?, ?, ?, ?)',
                       (symbol, timeframe, revision, payload.model_dump_json(), stamp))
        return payload.model_dump() | dict(revision=revision, approved_at=stamp, source='approved')
