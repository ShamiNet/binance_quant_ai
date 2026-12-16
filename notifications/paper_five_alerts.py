"""Paper-only zone notifications, persisted outbox, no trade side effects."""
import math
from execution.paper_trial import display_number as number, now


def enqueue(trial,identity,kind,text,at_ms):
    seen=trial.state.setdefault('zone_alert_seen',{})
    if identity in seen:return
    if kind.startswith('near') or kind=='buy_zone':
        cooldown=trial.state.setdefault('zone_alert_cooldown',{})
        key=identity.split(':')[0]+':'+kind
        if at_ms-cooldown.get(key,0)<15*60*1e3:return
        cooldown[key]=at_ms
    outbox=trial.state.setdefault('zone_alert_outbox',[])
    if len(outbox)>=50:
        trial.state['notification_error']='قائمة التنبيهات ممتلئة؛ تحقق من اتصال Telegram.'
        return
    seen[identity]=at_ms
    while len(seen)>150:seen.pop(next(iter(seen)))
    outbox.append(dict(id=identity,kind=kind,message=text,created_ms=at_ms,next_ms=at_ms,attempts=0))


def message(label,symbol,title,price,stop=None,target=None,extra=''):
    lines=[f'🧪 محاكاة 5 دقائق • '+{'baseline_v1':'الحالية • مقارنة','pullback_v2':'V2 • ارتداد مع الاتجاه','breakout_v2':'V2 • اختراق مؤكد'}.get(label,label),f'🪙 {symbol}',title,
           f'💵 السعر المرجعي: {number(price)} USDT']
    if stop is not None:lines.append(f'🛑 وقف الخسارة: {number(stop)} USDT')
    if target is not None:lines.append(f'🎯 هدف البيع: {number(target)} USDT')
    if extra:lines.append(extra)
    lines.append('⚠️ أموال افتراضية فقط • ليس أمر تداول حقيقيًا أو ضمان ربح')
    return '\n'.join(lines)


def entry_alerts(trial,label,symbol,book,at_ms):
    if not trial.state.get('zone_alerts',False):return
    pos=trial.state['position'];c=trial.state['candidates'].get(symbol) or {}
    if pos:
        if pos['symbol']==symbol and at_ms-pos['opened_ms']<=30000:
            enqueue(trial,f'{symbol}:opened:{pos["opened_ms"]}','opened',message(label,symbol,'🟢 تم الشراء الافتراضي',pos['entry_price'],pos['stop_loss'],pos['take_profit_1'],
              f'📦 الكمية: {number(pos["quantity"],8)}\n🧾 التكلفة مع الرسوم: {number(pos["cost"],4)} USDT'),at_ms)
        return
    if not c.get('timestamp'):return
    _,ask=trial.quote(book);checks=c.get('checks') or []
    waiting='؛ '.join(item.get('label','') for item in checks if not item.get('passed'))
    stamp=c['timestamp']
    if c.get('ready'):
        blocker=c.get('block_reason')
        extra=f'🚫 مانع التنفيذ: {blocker}' if blocker else 'التنفيذ الافتراضي الآلي متوقف؛ الإشارة ليست صفقة منفذة.'
        enqueue(trial,f'{symbol}:zone:{stamp}', 'buy_zone',message(label,symbol,'📍 وصلت الإشارة إلى منطقة شراء مستوفية للشروط الفنية',ask,c.get('stop_loss'),c.get('take_profit_1'),extra),at_ms)
        return
    # Proximity alone never qualifies: higher-frame and short-frame trend must agree.
    quality=bool(checks) and all(item.get('passed') for item in checks if item.get('label') in
        {'حالة سوق اتجاهية','اتجاه 15 دقيقة','اتجاه 5 دقائق','توافق اتجاه 5 دقائق'})
    references=[]
    price=c.get('price')
    if isinstance(price,(int,float)) and price>0:
        distance=c.get('breakout_distance_pct')
        if isinstance(distance,(int,float)) and distance>0:references.append(('اختراق القمة',price*(1+distance/100)))
        ema_distance=c.get('ema20_distance_pct')
        if c.get('setup')!='breakout_v2' and isinstance(ema_distance,(int,float)) and ema_distance>-100:
            references.append(('منطقة EMA20',price/(1+ema_distance/100)))
    references=[(name,p) for name,p in references if math.isfinite(p) and p>0]
    if not quality or not references:return
    name,reference=min(references,key=lambda item:abs(ask/item[1]-1))
    if abs(ask/reference-1)>.003:return
    enqueue(trial,f'{symbol}:near_buy:{stamp}','near_buy',message(label,symbol,'🔔 اقتراب من منطقة مراقبة للشراء • لم يتأكد الدخول',ask,c.get('stop_loss'),c.get('take_profit_1'),
      f'📍 {name}: {number(reference)} USDT\n⏳ المتبقي: {waiting or "تأكيد التنفيذ"}'),at_ms)


def exit_alerts(trial,label,symbol,book,before,at_ms):
    if not trial.state.get('zone_alerts',False) or not before or before['symbol']!=symbol:return
    bid,_=trial.quote(book)
    if trial.state['position'] is None:
        trade=trial.state['trades'][-1]
        reason={'stop_loss':'🛑 وقف الخسارة','target_1':'🎯 الهدف','time_exit':'⏱ الخروج الزمني'}.get(trade['reason'],trade['reason'])
        enqueue(trial,f'{symbol}:closed:{before["opened_ms"]}','closed',message(label,symbol,'🔴 تم البيع وإغلاق الصفقة الافتراضية',trade['exit_price'],extra=f'{reason}\n💰 الصافي بعد التكاليف: {number(trade["pnl"],4)} USDT'),at_ms)
        return
    for kind,ref,title in [('near_target',before['take_profit_1'],'🔔 اقتراب السعر من هدف البيع'),('near_stop',before['stop_loss'],'⚠️ اقتراب السعر من وقف الخسارة')]:
        if abs(bid/ref-1)<=.003:
            enqueue(trial,f'{symbol}:{kind}:{before["opened_ms"]}',kind,message(label,symbol,title,bid,before['stop_loss'],before['take_profit_1']),at_ms)
