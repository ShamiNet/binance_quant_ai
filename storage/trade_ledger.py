from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config.settings import settings


class TradeLedger:
    """سجل الصفقات المنفذة لحساب متوسط التكلفة وصافي الأرباح والخسائر المحققة (PnL)."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or (settings.base_dir / "quant_signals.db")
        self._init_table()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_table(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS executed_trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    order_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    quantity REAL NOT NULL,
                    price REAL NOT NULL,
                    usdt_amount REAL NOT NULL,
                    realized_pnl_usdt REAL,
                    realized_pnl_pct REAL,
                    timestamp_utc TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _get_open_cost_basis(self, conn: sqlite3.Connection, symbol: str) -> tuple[float, float]:
        """حساب الكمية المتبقية ومتوسط سعر الشراء المرجح لعملة محددة."""
        rows = conn.execute(
            "SELECT side, quantity, usdt_amount FROM executed_trades WHERE symbol = ? ORDER BY id ASC",
            (symbol,),
        ).fetchall()

        held_qty = 0.0
        held_cost = 0.0
        for row in rows:
            qty = float(row["quantity"])
            usdt = float(row["usdt_amount"])
            if row["side"] == "BUY":
                held_qty += qty
                held_cost += usdt
            elif row["side"] == "SELL" and held_qty > 0:
                avg_cost = held_cost / held_qty
                sold_qty = min(qty, held_qty)
                held_qty -= sold_qty
                held_cost -= sold_qty * avg_cost

        avg_entry = (held_cost / held_qty) if held_qty > 1e-12 else 0.0
        return held_qty, avg_entry

    def record_buy(
        self,
        order_id: str,
        symbol: str,
        quantity: float,
        price: float,
        spent_usdt: float,
    ) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO executed_trades
                (order_id, symbol, side, quantity, price, usdt_amount, realized_pnl_usdt, realized_pnl_pct, timestamp_utc)
                VALUES (?, ?, 'BUY', ?, ?, ?, NULL, NULL, ?)
                """,
                (order_id, symbol.upper(), quantity, price, spent_usdt, now_iso),
            )
            conn.commit()

    def record_sell(
        self,
        order_id: str,
        symbol: str,
        quantity: float,
        price: float,
        received_usdt: float,
    ) -> dict[str, float | None]:
        sym = symbol.upper()
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            held_qty, avg_entry = self._get_open_cost_basis(conn, sym)
            pnl_usdt: float | None = None
            pnl_pct: float | None = None

            if held_qty > 1e-12 and avg_entry > 0:
                cost_of_sold = quantity * avg_entry
                pnl_usdt = round(received_usdt - cost_of_sold, 4)
                pnl_pct = round(((price - avg_entry) / avg_entry) * 100.0, 2)

            conn.execute(
                """
                INSERT INTO executed_trades
                (order_id, symbol, side, quantity, price, usdt_amount, realized_pnl_usdt, realized_pnl_pct, timestamp_utc)
                VALUES (?, ?, 'SELL', ?, ?, ?, ?, ?, ?)
                """,
                (order_id, sym, quantity, price, received_usdt, pnl_usdt, pnl_pct, now_iso),
            )
            conn.commit()

        return {"realized_pnl_usdt": pnl_usdt, "realized_pnl_pct": pnl_pct}

    def get_summary(self, limit: int = 50) -> dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM executed_trades ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()

            stats_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_orders,
                    SUM(CASE WHEN side = 'SELL' AND realized_pnl_usdt IS NOT NULL THEN 1 ELSE 0 END) AS closed_trades,
                    SUM(CASE WHEN side = 'SELL' AND realized_pnl_usdt > 0 THEN 1 ELSE 0 END) AS winning_trades,
                    COALESCE(SUM(CASE WHEN side = 'SELL' THEN realized_pnl_usdt ELSE 0 END), 0.0) AS total_pnl_usdt
                FROM executed_trades
                """
            ).fetchone()

        closed_trades = int(stats_row["closed_trades"] or 0)
        winning_trades = int(stats_row["winning_trades"] or 0)
        win_rate = round((winning_trades / closed_trades) * 100.0, 1) if closed_trades > 0 else 0.0

        trades = [
            {
                "id": int(r["id"]),
                "order_id": r["order_id"],
                "symbol": r["symbol"],
                "side": r["side"],
                "quantity": float(r["quantity"]),
                "price": float(r["price"]),
                "usdt_amount": round(float(r["usdt_amount"]), 2),
                "realized_pnl_usdt": round(float(r["realized_pnl_usdt"]), 2)
                if r["realized_pnl_usdt"] is not None
                else None,
                "realized_pnl_pct": round(float(r["realized_pnl_pct"]), 2)
                if r["realized_pnl_pct"] is not None
                else None,
                "timestamp_utc": r["timestamp_utc"],
            }
            for r in rows
        ]

        return {
            "total_orders": int(stats_row["total_orders"] or 0),
            "closed_trades": closed_trades,
            "winning_trades": winning_trades,
            "win_rate_pct": win_rate,
            "total_realized_pnl_usdt": round(float(stats_row["total_pnl_usdt"] or 0.0), 2),
            "trades": trades,
        }