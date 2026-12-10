from __future__ import annotations

import argparse
import asyncio
import sys

import pandas as pd

from ai.trainer import SpotAIModelTrainer
from core.logger import get_logger
from data.binance_client import BinanceDataClient

logger = get_logger("train_ai")


async def run_training_pipeline(
    timeframe: str,
    top_coins: int,
    candles_per_coin: int,
    horizon: int,
    trials: int,
) -> None:
    logger.info(
        "=== بدء التدريب الاحترافي (Ensemble + Optuna) | الفريم: %s | العملات: %d | الشموع: %d | التجارب: %d ===",
        timeframe,
        top_coins,
        candles_per_coin,
        trials,
    )

    symbol_dfs: dict[str, pd.DataFrame] = {}

    async with BinanceDataClient(use_auth=False) as client:
        liquid_coins = await client.get_top_liquid_symbols(
            limit=top_coins,
            min_quote_volume=20_000_000.0,
        )
        symbols = [c["symbol"] for c in liquid_coins]
        if "BTC/USDT" not in symbols:
            symbols.insert(0, "BTC/USDT")

        for symbol in symbols:
            try:
                df = await client.fetch_extended_ohlcv(
                    symbol=symbol,
                    timeframe=timeframe,
                    total_candles=candles_per_coin,
                )
                symbol_dfs[symbol] = df
                logger.info("تم سحب %d شمعة لـ %s", len(df), symbol)
                await asyncio.sleep(0.2)
            except Exception as exc:
                logger.warning("تعذر سحب بيانات %s: %s", symbol, exc)

    trainer = SpotAIModelTrainer()
    metrics = trainer.train_from_datasets(
        symbol_dfs=symbol_dfs,
        timeframe=timeframe,
        horizon=horizon,
        n_trials=trials,
    )

    print("\n" + "=" * 65)
    print(f"تقرير التدريب الاحترافي المجمّع (LGB + CatBoost + XGB) — فريم {metrics.timeframe}")
    print("=" * 65)
    print(f"إجمالي العينات المحللة:   {metrics.total_samples:,}")
    print(f"عينات التدريب المعزولة:   {metrics.train_samples:,}")
    print(f"عينات الاختبار النهائي:   {metrics.test_samples:,}")
    print(f"نسبة الفرص الإيجابية:     {metrics.positive_rate_pct:.2f}%")
    print(f"دقة الاختبار (Accuracy):  {metrics.test_accuracy_pct:.2f}%")
    print(f"دقة التوقع (Precision):   {metrics.test_precision_pct:.2f}%")
    print(f"معيار التمييز (ROC-AUC):  {metrics.test_roc_auc:.4f}")
    print(f"أقوى 5 مؤشرات تأثيراً:    {', '.join(metrics.top_features)}")
    print(f"مسار النموذج المحفوظ:     {metrics.model_path}")
    print("=" * 65 + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="تدريب نموذج الذكاء الاصطناعي الاحترافي للسوق الفوري")
    parser.add_argument("--tf", type=str, default="1h", help="الفريم الزمني (مثال: 15m, 1h, 4h)")
    parser.add_argument("--coins", type=int, default=20, help="عدد العملات عالية السيولة للتدريب")
    parser.add_argument("--candles", type=int, default=7555, help="عدد الشموع التاريخية لكل عملة")
    parser.add_argument("--horizon", type=int, default=24, help="أفق التنبؤ بالشموع")
    parser.add_argument("--trials", type=int, default=35, help="عدد تجارب Optuna لتحسين المعاملات")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        asyncio.run(
            run_training_pipeline(
                timeframe=args.tf,
                top_coins=args.coins,
                candles_per_coin=args.candles,
                horizon=args.horizon,
                trials=args.trials,
            )
        )
    except Exception as exc:
        logger.exception("فشل تدريب النموذج: %s", exc)
        sys.exit(1)