from __future__ import annotations

import argparse
import asyncio
import sys

from backtest.engine import SpotBacktestEngine
from core.logger import get_logger
from data.binance_client import BinanceDataClient

logger = get_logger("run_backtest")


async def execute_backtest(
    symbol: str,
    timeframe: str,
    candles: int,
    capital: float,
    trade_size: float,
) -> None:
    logger.info(
        "=== بدء الاختبار التاريخي | الزوج: %s | الفريم: %s | الشموع: %d ===",
        symbol,
        timeframe,
        candles,
    )

    async with BinanceDataClient(use_auth=False) as client:
        df = await client.fetch_historical_ohlcv(
            symbol=symbol,
            timeframe=timeframe,
            limit=candles,
        )

    engine = SpotBacktestEngine(
        initial_capital=capital,
        trade_amount_usdt=trade_size,
    )
    report = engine.run(symbol=symbol, timeframe=timeframe, df=df)

    print("\n" + "=" * 60)
    print(f"تقرير الاختبار التاريخي (SPOT ONLY) — {report.symbol} ({report.timeframe})")
    print("=" * 60)
    print(f"رأس المال الابتدائي:    ${report.initial_capital:,.2f}")
    print(f"رأس المال النهائي:      ${report.final_capital:,.2f}")
    print(f"صافي الربح / الخسارة:   ${report.net_profit_usdt:+,.2f} ({report.net_profit_pct:+.2f}%)")
    print(f"إجمالي الصفقات:         {report.total_trades}")
    print(f"الصفقات الرابحة:        {report.winning_trades}")
    print(f"الصفقات الخاسرة:        {report.losing_trades}")
    print(f"نسبة النجاح (Win Rate): {report.win_rate_pct:.2f}%")
    print(f"أقصى تراجع (Drawdown):  {report.max_drawdown_pct:.2f}%")
    print("=" * 60)

    if report.trades:
        print("\nآخر 5 صفقات منفذة في المحاكاة:")
        for t in report.trades[-5:]:
            print(
                f"  • دخول: {t.entry_time.strftime('%Y-%m-%d %H:%M')} ({t.entry_price:.4g}) "
                f"-> خروج: {t.exit_time.strftime('%Y-%m-%d %H:%M')} ({t.exit_price:.4g}) "
                f"| {t.exit_reason} | الصافي: ${t.pnl_usdt:+.2f} ({t.pnl_pct:+.2f}%)"
            )
    print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="محرك الاختبار التاريخي لاستراتيجية بايننس الفورية")
    parser.add_argument("--symbol", type=str, default="BTC/USDT", help="زوج العملة (مثال: BTC/USDT)")
    parser.add_argument("--tf", type=str, default="1h", help="الفريم الزمني (مثال: 15m, 1h, 4h)")
    parser.add_argument("--candles", type=int, default=1000, help="عدد الشموع التاريخية (الحد الأقصى 1000)")
    parser.add_argument("--capital", type=float, default=1000.0, help="رأس المال الافتراضي بالدولار")
    parser.add_argument("--size", type=float, default=200.0, help="حجم الصفقة الواحدة بالدولار")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        asyncio.run(
            execute_backtest(
                symbol=args.symbol.upper(),
                timeframe=args.tf,
                candles=args.candles,
                capital=args.capital,
                trade_size=args.size,
            )
        )
    except Exception as exc:
        logger.exception("خطأ أثناء الاختبار التاريخي: %s", exc)
        sys.exit(1)