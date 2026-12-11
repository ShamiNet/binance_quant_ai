"""Public Binance Spot history only; never credentials, orders or Telegram."""
import argparse
import json
from urllib.parse import urlencode
from urllib.request import urlopen
import pandas as pd
from backtest.strategy_comparison import compare


def fetch(symbol, interval, start, end):
    cursor = int(start.timestamp()*1e3)
    finish = int(end.timestamp()*1e3)
    rows = []
    while cursor < finish:
        query = urlencode(dict(symbol=symbol.replace('/', ''), interval=interval, startTime=cursor, endTime=finish-1, limit=int(1e3)))
        with urlopen('https://api.binance.com/api/v3/klines?'+query, timeout=30) as response:
            batch = json.load(response)
        if not batch:
            break
        next_cursor = int(batch[-1][6])+1
        if next_cursor <= cursor:
            raise ValueError('Public history did not advance.')
        rows.extend(batch)
        cursor = next_cursor
    frame = pd.DataFrame([dict(time=pd.to_datetime(row[0], unit='ms', utc=True), open=float(row[1]), high=float(row[2]), low=float(row[3]), close=float(row[4]), volume=float(row[5])) for row in rows])
    if frame.empty:
        raise ValueError('No public history returned.')
    return frame.drop_duplicates('time').set_index('time').sort_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--symbol', default='BTC/USDT')
    parser.add_argument('--start', required=True)
    parser.add_argument('--end', required=True)
    parser.add_argument('--target-atr', type=float, choices=(3.,5.), default=3.)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    if start.tzinfo is None or end.tzinfo is None:
        parser.error('Use explicit UTC timestamps.')
    warmup = start-pd.Timedelta(days=365)
    h, d = fetch(args.symbol,'4h',warmup,end), fetch(args.symbol,'1d',warmup,end)
    result = compare(h,d,start,end,symbol=args.symbol,target_atr=args.target_atr)
    result['source'] = 'Binance public Spot klines; UTC opening timestamps'
    with open(args.output,'w',encoding='utf-8') as output:
        json.dump(result,output,ensure_ascii=False,allow_nan=False,indent=2)


if __name__ == '__main__':
    main()
