"""Server-owned paper monitoring, intentionally separate from Testnet execution."""
import asyncio
import hashlib
import time
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from analysis.coin_inspector import CoinInspector
from data.binance_client import BinanceDataClient
from execution.paper_trial import PaperTrial, now
from notifications.telegram_notifier import TelegramNotifier
from notifications.paper_five_alerts import enqueue

router = APIRouter(prefix='/paper-trial', tags=['Paper trial'])
_engine = None
_lock = asyncio.Lock()
_task = None


def engine():
    global _engine
    if _engine is None:
        folder = Path(__file__).resolve().parents[1] / 'state'
        folder.mkdir(exist_ok=True)
        _engine = PaperTrial(folder / 'paper_trial.sqlite3')
    return _engine


class TrialSettings(BaseModel):
    monitoring: bool
    auto_paper: bool = False
    telegram: bool = False


@router.get('/status')
async def status():
    async with _lock:
        return engine().snapshot()


@router.post('/settings')
async def configure(req: TrialSettings):
    async with _lock:
        if req.telegram and not TelegramNotifier().is_configured:
            raise HTTPException(status_code=409, detail='إعدادات Telegram غير مكتملة على الخادم.')
        try:
            engine().configure(req.monitoring, req.auto_paper, req.telegram)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        return engine().snapshot()


async def cycle():
    async with _lock:
        trial = engine()
        if not trial.state['monitoring']:
            return
        day = now()[:10]
        if trial.state['day'] != day:
            trial.state.update(day=day, daily_pnl=0.)
        events = []
        trial.state['error'] = None
    client = BinanceDataClient(use_auth=False)
    try:
        await client.exchange.load_markets()
        inspector = CoinInspector(client=client)
        pos = trial.state['position']
        if pos:
            book = await fresh_book(client, pos['symbol'])
            async with _lock:
                events.extend(trial.mark_position(pos['symbol'], book))
                trial.save()
        for symbol in trial.symbols:
            try:
                report = await inspector.inspect(symbol=symbol, timeframe='15m')
                book = await fresh_book(client, symbol)
                async with _lock:
                    if not trial.state['monitoring']:
                        break
                    events.extend(trial.consider(report, book, client.exchange.markets[symbol],
                        lambda quantity, pair=symbol: client.exchange.amount_to_precision(pair, quantity)))
                    trial.save()
            except Exception:
                async with _lock:
                    trial.state['candidates'][symbol] = dict(symbol=symbol, status='error', at=now(),
                        block_reason='تعذر تحديث بيانات الزوج؛ لا يُسمح بدخول جديد عليه.')
        async with _lock:
            trial.state['last_cycle'] = now()
    except Exception:
        async with _lock:
            trial.state['error'] = 'تعذر تحديث السوق؛ المحاكاة تنتظر بيانات حديثة.'
    finally:
        await client.close()
        async with _lock:
            if trial.state['telegram']:
                for event in events:
                    symbol=next((pair for pair in trial.symbols if pair in event['message']),'trial15')
                    identity=hashlib.sha256((event['at']+event['kind']+event['message']).encode()).hexdigest()
                    kind={'approaching':'near_buy','ready':'buy_zone'}.get(event['kind'],event['kind'])
                    text='⏱ تجربة 25 USDT • فريم 15 دقيقة\n📊 الاستراتيجية: النموذج الفني وتأكيد المستشار\n'+event['message']
                    enqueue(trial,f'{symbol}:15m:{identity}',kind,text,int(datetime.now(timezone.utc).timestamp()*1e3))
            trial.save()


async def fresh_book(client, symbol):
    started = time.monotonic()
    book = await client.exchange.fetch_order_book(symbol, limit=20)
    if time.monotonic() - started > 15:
        raise ValueError('تأخر دفتر الأوامر؛ لا يُستخدم للتنفيذ الافتراضي')
    timestamp = book.get('timestamp')
    if timestamp and abs(datetime.now(timezone.utc).timestamp() - timestamp / 1e3) > 15:
        raise ValueError('بيانات دفتر الأوامر قديمة')
    PaperTrial.quote(book)
    book['received_at'] = now()
    book['source'] = 'binance_spot_mainnet'
    return book


async def run():
    while True:
        try:
            await cycle()
        except asyncio.CancelledError:
            raise
        except Exception:
            # A temporary storage failure must not permanently stop the worker.
            pass
        await asyncio.sleep(30)


def start():
    global _task
    if _task is None or _task.done():
        _task = asyncio.create_task(run(), name='paper_trial')


async def stop():
    global _task
    if _task:
        _task.cancel()
        try:
            await _task
        except asyncio.CancelledError:
            pass
        _task = None
