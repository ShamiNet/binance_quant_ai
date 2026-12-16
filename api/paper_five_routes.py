"""Independent public-market paper worker; no order submission interfaces."""
import asyncio
import json
import html
import copy
from datetime import datetime, timezone
from pathlib import Path
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from api.paper_trial_routes import fresh_book
from data.binance_client import BinanceDataClient
from execution.paper_five import PaperFive
from execution.paper_five_comparison import ComparisonFive
from execution.paper_trial import now
from notifications.paper_five_alerts import entry_alerts, exit_alerts
from notifications.telegram_notifier import TelegramNotifier
router=APIRouter(prefix='/paper-five',tags=['5m paper'])
_lock=asyncio.Lock()
_engine=None
_task=None
_comparisons=None
_alert_task=None

def engine():
    global _engine
    if _engine is None:
        folder=Path(__file__).resolve().parents[1]/'state'
        folder.mkdir(exist_ok=True)
        _engine=PaperFive(folder/'paper_five.sqlite3')
    return _engine
class Settings(BaseModel):
    monitoring: bool
    auto_paper: bool=False
    zone_alerts: bool | None=None
@router.get('/status')
async def status():
    async with _lock: return engine().snapshot()
@router.post('/settings')
async def configure(req: Settings):
    if req.zone_alerts is True and not TelegramNotifier().is_configured:raise HTTPException(409,'إعدادات Telegram غير مكتملة على الخادم.')
    async with _lock:
        try:
            engine().configure(req.monitoring,req.auto_paper,False)
            if req.zone_alerts is not None:
                engine().state['zone_alerts']=req.zone_alerts
                engine().save()
        except ValueError as e: raise HTTPException(409,str(e)) from None
        return engine().snapshot()
def comparisons():
    global _comparisons
    if _comparisons is None:
        folder=Path(__file__).resolve().parents[1]/'state'
        folder.mkdir(exist_ok=True)
        _comparisons={}
        for mode in ['baseline_v1','pullback_v2','breakout_v2']:
            path=folder/('paper_five_shadow_'+mode+'.sqlite3')
            existed=path.exists()
            trial=PaperFive(path) if mode=='baseline_v1' else ComparisonFive(path,mode)
            if not existed: trial.configure(True,True,False)
            _comparisons[mode]=trial
    return _comparisons

@router.get('/comparison')
async def comparison_status():
    async with _lock:
        path=Path(__file__).resolve().parents[1]/'state/paper_five_comparison_report.json'
        try: report=json.loads(path.read_text())
        except (OSError,ValueError): report=None
        return dict(wallets={key:trial.snapshot() for key,trial in comparisons().items()},historical=report)

@router.post('/comparison-settings')
async def comparison_settings(req: Settings):
    if req.zone_alerts is True and not TelegramNotifier().is_configured:raise HTTPException(409,'إعدادات Telegram غير مكتملة على الخادم.')
    async with _lock:
        trials=list(comparisons().values())
        if not req.monitoring and any(t.state['position'] for t in trials):
            raise HTTPException(409,'توجد صفقة مقارنة مفتوحة؛ أوقف الدخول الآلي واترك المتابعة.')
        for trial in trials:
            if req.zone_alerts is not None:trial.state['zone_alerts']=req.zone_alerts
            trial.configure(req.monitoring,req.auto_paper,False)
        return {'updated':True}

async def cycle():
    async with _lock:
        named=[('النسخة الحالية',engine()),*[(key,trial) for key,trial in comparisons().items()]]
        labels={id(trial):name for name,trial in named}
        trials=[trial for name,trial in named]
        active=[t for t in trials if t.state['monitoring']]
        if not active:return
        for trial in active:
            if trial.state['day']!=now()[:10]:trial.state.update(day=now()[:10],daily_pnl=0.)
    client=BinanceDataClient(use_auth=False)
    try:
        await client.exchange.load_markets()
        for symbol in engine().symbols:
            if any(t.state['position'] and t.state['position']['symbol']==symbol for t in active):
                book=await fresh_book(client,symbol)
                async with _lock:
                    for trial in active:
                        before=copy.deepcopy(trial.state['position'])
                        at_ms=int(datetime.now(timezone.utc).timestamp()*1e3)
                        trial.update_exit(symbol,book,at_ms)
                        if labels[id(trial)]!='baseline_v1' or not engine().state['monitoring']:exit_alerts(trial,labels[id(trial)],symbol,book,before,at_ms)
                        trial.save()
        for symbol in engine().symbols:
            rows=await client.exchange.fetch_ohlcv(symbol,'5m',limit=300)
            book=await fresh_book(client,symbol)
            async with _lock:
                for trial in active:
                    if not trial.state['monitoring']:continue
                    trial.consider_five(symbol,rows,book,client.exchange.markets[symbol],lambda q:client.exchange.amount_to_precision(symbol,q))
                    if labels[id(trial)]!='baseline_v1' or not engine().state['monitoring']:entry_alerts(trial,labels[id(trial)],symbol,book,int(datetime.now(timezone.utc).timestamp()*1e3))
                    trial.save()
        async with _lock:
            for trial in active:trial.state.update(last_cycle=now(),error=None)
    except Exception:
        async with _lock:
            for trial in active:trial.state['error']='تعذر تحديث السوق؛ لا تُفتح صفقة ببيانات غير مؤكدة.'
    finally:
        await client.close()
        async with _lock:
            for trial in active:trial.save()
async def run():
    while True:
        try: await cycle()
        except asyncio.CancelledError: raise
        except Exception: pass
        await asyncio.sleep(10)
async def send_alerts():
    while True:
        try:
            notifier=TelegramNotifier()
            if notifier.is_configured:
                async with _lock:
                    current=int(datetime.now(timezone.utc).timestamp()*1e3)
                    from api.paper_trial_routes import engine as fifteen_engine
                    fifteen=fifteen_engine()
                    sources=[(trial,bool(trial.state.get('zone_alerts')),_lock) for trial in [engine(),*comparisons().values()]]
                    # The 15m worker persists its outbox using the same schema; one shared sender avoids parallel Telegram sends.
                    from api.paper_trial_routes import _lock as fifteen_lock
                    sources.append((fifteen,bool(fifteen.state.get('telegram')),fifteen_lock))
                    available=[(trial,item,guard) for trial,enabled,guard in sources if enabled for item in trial.state.get('zone_alert_outbox',[]) if item['next_ms']<=current]
                    available.sort(key=lambda pair:(pair[1]['kind'] not in {'opened','closed'},pair[1]['created_ms']))
                    selected=available[0] if available else None
                if selected:
                    trial,item,guard=selected
                    age=current-item['created_ms']
                    ttl=24*60*60*1e3 if item['kind'] in {'opened','closed'} else 3*60*1e3
                    delivered=False
                    if age<=ttl:delivered=await notifier.send_text(html.escape(item['message']))
                    async with guard:
                        if item in trial.state.get('zone_alert_outbox',[]):
                            if delivered or age>ttl:trial.state['zone_alert_outbox'].remove(item)
                            else:
                                item['attempts']+=1
                                item['next_ms']=int(datetime.now(timezone.utc).timestamp()*1e3)+min(300,15*2**item['attempts'])*int(1e3)
                                if item['attempts']>=5:
                                    trial.state['zone_alert_outbox'].remove(item)
                                    trial.state['failed_alerts']=(trial.state.get('failed_alerts',[])+[item])[-10:]
                            trial.state['notification_error']=None if delivered else 'تعذر تسليم التنبيه أو انتهت صلاحيته؛ لم يتأثر التنفيذ الافتراضي.'
                            trial.save()
        except asyncio.CancelledError:raise
        except Exception:pass
        await asyncio.sleep(1)

def start():
    global _task,_alert_task
    if _task is None or _task.done(): _task=asyncio.create_task(run(),name='paper_five')
    if _alert_task is None or _alert_task.done():_alert_task=asyncio.create_task(send_alerts(),name='paper_five_alerts')
async def stop():
    for task in [_task,_alert_task]:
        if task:
            task.cancel()
            try:await task
            except asyncio.CancelledError:pass
