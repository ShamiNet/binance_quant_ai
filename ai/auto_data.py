"""Public Binance candles only; no trading or account credentials are used."""
import asyncio
import time
import ccxt.async_support as ccxt_async
import pandas as pd
from ai.auto_policy import BAR_SECONDS, evaluation_bars, horizon

SYMBOLS = ('BTC/USDT', 'ETH/USDT', 'SOL/USDT', 'BNB/USDT', 'XRP/USDT',
           'DOGE/USDT', 'ADA/USDT', 'AVAX/USDT', 'LINK/USDT', 'SUI/USDT')


async def fetch_history(exchange, symbol, timeframe, start, count):
    rows = []
    cursor = start
    step = BAR_SECONDS[timeframe] * 10**3
    while count > 0:
        size = min(count, 999)
        batch = await exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=cursor, limit=size)
        if not batch:
            break
        if int(batch[-1][0]) < cursor:
            raise ValueError('History did not advance')
        rows.extend(batch)
        cursor = int(batch[-1][0]) + step
        count -= len(batch)
        if len(batch) < size:
            break
    frame = pd.DataFrame([row[:6] for row in rows],
                         columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    frame = frame.drop_duplicates('timestamp').sort_values('timestamp')
    frame.index = pd.to_datetime(frame['timestamp'], unit='ms', utc=True)
    return frame


async def _fetch(timeframe, pending):
    step = BAR_SECONDS[timeframe]
    count = 18 * 10**2
    start = time.time() - count * step
    if pending:
        span = pending['horizon']
        count = 3 * 10**2 + evaluation_bars(timeframe, span) + span + 2
        start = pending['created'] - 3 * 10**2 * step
    # Align to candle opens so pagination does not discard the first evaluation bar.
    start = int(start // step) * step * 10**3
    exchange = ccxt_async.binance({'enableRateLimit': True, 'timeout': 25 * 10**3})
    frames = {}
    try:
        for symbol in SYMBOLS:
            try:
                frame = await fetch_history(exchange, symbol, timeframe, start, count)
                if len(frame) >= 120:
                    frames[symbol] = frame
            except Exception:
                continue
    finally:
        await exchange.close()
    if len(frames) < 3 or 'BTC/USDT' not in frames:
        raise ValueError('Insufficient public history')
    return frames


def fetch_datasets(timeframe, pending):
    return asyncio.run(_fetch(timeframe, pending))
