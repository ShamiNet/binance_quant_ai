from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import pandas as pd

from analysis.indicators import add_technical_indicators


@dataclass(frozen=True)
class TradeRecord:
    entry_time: datetime
    exit_time: datetime
    entry_price: float
    exit_price: float
    exit_reason: str
    pnl_usdt: float
    pnl_pct: float


@dataclass(frozen=True)
class BacktestReport:
    symbol: str
    timeframe: str
    candles_count: int
    initial_capital: float
    final_capital: float
    net_profit_usdt: float
    net_profit_pct: float
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate_pct: float
    max_drawdown_pct: float
    trades: list[TradeRecord]


class SpotBacktestEngine:
    """محرك اختبار تاريخي واقعي للسوق الفوري (Spot Only) مع احتساب عمولات المنصة."""

    def __init__(
        self,
        initial_capital: float = 1000.0,
        trade_amount_usdt: float = 200.0,
        fee_rate: float = 0.001,  # 0.1% عمولة بايننس الفورية القياسية
    ) -> None:
        if trade_amount_usdt > initial_capital:
            raise ValueError("مبلغ الصفقة الواحدة لا يمكن أن يتجاوز رأس المال الكلي.")
        self.initial_capital = initial_capital
        self.trade_amount_usdt = trade_amount_usdt
        self.fee_rate = fee_rate

    def run(self, symbol: str, timeframe: str, df: pd.DataFrame) -> BacktestReport:
        enriched = add_technical_indicators(df)

        capital = self.initial_capital
        peak_capital = capital
        max_drawdown = 0.0

        in_position = False
        entry_price = 0.0
        entry_time: datetime | None = None
        stop_loss = 0.0
        take_profit = 0.0
        allocated_usdt = 0.0
        coin_qty = 0.0

        trades: list[TradeRecord] = []

        # نبدأ من الشمعة 200 لضمان استقرار مؤشر EMA 200
        for i in range(200, len(enriched)):
            current = enriched.iloc[i]
            prev = enriched.iloc[i - 1]
            prev2 = enriched.iloc[i - 2]

            bar_time = current.name.to_pydatetime()
            bar_open = float(current["open"])
            bar_high = float(current["high"])
            bar_low = float(current["low"])

            # 1. إدارة الصفقة المفتوحة حالياً
            if in_position and entry_time is not None:
                exit_price: float | None = None
                exit_reason = ""

                # الأولوية لوقف الخسارة إذا ضرب السعر الحدين في نفس الشمعة (تحفظاً وواقعية)
                if bar_low <= stop_loss:
                    exit_price = min(bar_open, stop_loss)
                    exit_reason = "وقف خسارة (SL)"
                elif bar_high >= take_profit:
                    exit_price = max(bar_open, take_profit)
                    exit_reason = "تحقيق الهدف (TP)"

                if exit_price is not None:
                    gross_return = coin_qty * exit_price
                    sell_fee = gross_return * self.fee_rate
                    net_return = gross_return - sell_fee

                    pnl_usdt = net_return - allocated_usdt
                    pnl_pct = (pnl_usdt / allocated_usdt) * 100.0

                    capital += net_return
                    if capital > peak_capital:
                        peak_capital = capital
                    dd = ((peak_capital - capital) / peak_capital) * 100.0
                    if dd > max_drawdown:
                        max_drawdown = dd

                    trades.append(
                        TradeRecord(
                            entry_time=entry_time,
                            exit_time=bar_time,
                            entry_price=entry_price,
                            exit_price=exit_price,
                            exit_reason=exit_reason,
                            pnl_usdt=pnl_usdt,
                            pnl_pct=pnl_pct,
                        )
                    )
                    in_position = False
                    continue

            # 2. البحث عن إشارة شراء فوري جديدة عند إغلاق الشمعة السابقة (prev)
            if not in_position and capital >= self.trade_amount_usdt:
                c_price = float(prev["close"])
                ema_20 = float(prev["ema_20"])
                ema_50 = float(prev["ema_50"])
                rsi = float(prev["rsi_14"])
                macd_hist = float(prev["macd_hist"])
                prev_macd_hist = float(prev2["macd_hist"])
                atr = float(prev["atr_14"])
                vol_ratio = float(prev["volume_ratio"])

                signal_valid = (
                    atr > 0
                    and c_price > ema_50
                    and ema_20 > ema_50
                    and 45.0 <= rsi <= 68.0
                    and macd_hist > 0
                    and macd_hist > prev_macd_hist
                    and vol_ratio >= 1.05
                )

                if signal_valid:
                    # التنفيذ الفعلي يكون عند افتتاح الشمعة الحالية (bar_open)
                    allocated_usdt = self.trade_amount_usdt
                    buy_fee = allocated_usdt * self.fee_rate
                    net_invested = allocated_usdt - buy_fee

                    entry_price = bar_open
                    entry_time = bar_time
                    coin_qty = net_invested / entry_price
                    capital -= allocated_usdt

                    stop_loss = entry_price - (1.5 * atr)
                    take_profit = entry_price + (2.5 * atr)
                    in_position = True

        # إغلاق أي صفقة لا تزال مفتوحة عند آخر شمعة بسعر الإغلاق لتقييم المحفظة
        if in_position and entry_time is not None:
            last_close = float(enriched.iloc[-1]["close"])
            gross_return = coin_qty * last_close
            net_return = gross_return * (1.0 - self.fee_rate)
            pnl_usdt = net_return - allocated_usdt
            pnl_pct = (pnl_usdt / allocated_usdt) * 100.0
            capital += net_return
            trades.append(
                TradeRecord(
                    entry_time=entry_time,
                    exit_time=enriched.index[-1].to_pydatetime(),
                    entry_price=entry_price,
                    exit_price=last_close,
                    exit_reason="إغلاق نهاية الفترة",
                    pnl_usdt=pnl_usdt,
                    pnl_pct=pnl_pct,
                )
            )

        total_trades = len(trades)
        winning_trades = sum(1 for t in trades if t.pnl_usdt > 0)
        losing_trades = total_trades - winning_trades
        win_rate = (winning_trades / total_trades * 100.0) if total_trades > 0 else 0.0
        net_profit_usdt = capital - self.initial_capital
        net_profit_pct = (net_profit_usdt / self.initial_capital) * 100.0

        return BacktestReport(
            symbol=symbol,
            timeframe=timeframe,
            candles_count=len(enriched),
            initial_capital=self.initial_capital,
            final_capital=capital,
            net_profit_usdt=net_profit_usdt,
            net_profit_pct=net_profit_pct,
            total_trades=total_trades,
            winning_trades=winning_trades,
            losing_trades=losing_trades,
            win_rate_pct=win_rate,
            max_drawdown_pct=max_drawdown,
            trades=trades,
        )