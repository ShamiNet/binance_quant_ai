from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from analysis.scanner import SpotSignal
from config.settings import settings
from core.logger import get_logger

logger = get_logger(__name__)


class SignalDatabase:
    """قاعدة بيانات SQLite لتخزين إشارات السوق الفوري ومنع تكرار التنبيهات."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or (settings.base_dir / "quant_signals.db")
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS spot_signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    candle_time TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    stop_loss REAL NOT NULL,
                    take_profit_1 REAL NOT NULL,
                    take_profit_2 REAL NOT NULL,
                    rsi_14 REAL NOT NULL,
                    volume_ratio REAL NOT NULL,
                    ai_confidence_pct REAL,
                    reasons_json TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(symbol, timeframe, candle_time)
                )
                """
            )
            conn.commit()

    def is_signal_already_sent(self, signal: SpotSignal) -> bool:
        """التحقق مما إذا كانت هذه الإشارة لنفس الشمعة قد أُرسلت مسبقاً."""
        candle_iso = signal.candle_time.isoformat()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT 1 FROM spot_signals
                WHERE symbol = ? AND timeframe = ? AND candle_time = ?
                LIMIT 1
                """,
                (signal.symbol, signal.timeframe, candle_iso),
            ).fetchone()
            return row is not None

    def save_signal(self, signal: SpotSignal) -> bool:
        """حفظ الإشارة الجديدة وإرجاع True إذا تم حفظها لأول مرة."""
        candle_iso = signal.candle_time.isoformat()
        reasons_str = json.dumps(signal.reasons, ensure_ascii=False)
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO spot_signals (
                        symbol, timeframe, candle_time, entry_price,
                        stop_loss, take_profit_1, take_profit_2,
                        rsi_14, volume_ratio, ai_confidence_pct, reasons_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        signal.symbol,
                        signal.timeframe,
                        candle_iso,
                        signal.entry_price,
                        signal.stop_loss,
                        signal.take_profit_1,
                        signal.take_profit_2,
                        signal.rsi_14,
                        signal.volume_ratio,
                        signal.ai_confidence_pct,
                        reasons_str,
                    ),
                )
                conn.commit()
            return True
        except sqlite3.IntegrityError:
            return False

    def get_recent_signals(self, limit: int = 25) -> list[dict[str, Any]]:
        """استرجاع أحدث الإشارات المحفوظة لعرضها في لوحة التحكم أو التطبيق."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM spot_signals
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["reasons"] = json.loads(item.pop("reasons_json", "[]"))
            results.append(item)
        return results