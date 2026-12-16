"""Independent rule-based 5m paper wallet. No exchange order API imports."""
import math
from datetime import datetime, timezone
from execution.paper_trial import PaperTrial, now, positive

STEP = 5 * 60 * int(1e3)


def ema(values, period):
    result = values[0]
    for value in values[1:]:
        result += 2 / (period + 1) * (value - result)
    return result


def evaluate(rows, at_ms):
    rows = [r for r in rows if r[0] + STEP <= at_ms][-300:]
    if len(rows) < 180 or any(rows[i][0] - rows[i-1][0] != STEP for i in range(1, len(rows))):
        return dict(ready=False, reasons=['بيانات مغلقة غير كافية أو توجد فجوات'])
    for row in rows:
        if len(row) < 6 or any(not math.isfinite(float(v)) for v in row[:6]) or min(row[1:5]) <= 0 or row[5] < 0:
            raise ValueError('Invalid OHLCV')
    closed15 = []
    for i in range(len(rows)-2):
        group = rows[i:i+3]
        if group[0][0] % (3 * STEP) == 0 and group[-1][0] + STEP <= at_ms:
            closed15.append(group[-1][4])
    if at_ms - (rows[-1][0] + STEP) > 2 * STEP:
        return dict(ready=False,reasons=['آخر شمعة مغلقة قديمة'])
    close = [r[4] for r in rows]
    last, prev = rows[-1], rows[-2]
    trend = len(closed15) >= 50 and ema(closed15,20) > ema(closed15,50) and closed15[-1] > ema(closed15,20)
    trend5 = ema(close,20) > ema(close,50)
    volume = last[5] >= sum(r[5] for r in rows[-21:-1]) / 20 * 1.2
    pullback = prev[4] <= ema(close[:-1],20) and last[4] > ema(close,20)
    breakout = last[4] > max(r[2] for r in rows[-13:-1])
    atr = sum(max(rows[i][2]-rows[i][3], abs(rows[i][2]-rows[i-1][4]), abs(rows[i][3]-rows[i-1][4])) for i in range(len(rows)-14,len(rows))) / 14
    stop = last[4] - 1.2 * atr
    target = last[4] + 2. * (last[4]-stop)
    gates = [(trend,'اتجاه 15 دقيقة','اتجاه 15 دقيقة غير مؤكد'), (trend5,'اتجاه 5 دقائق','اتجاه 5 دقائق غير صاعد'),
             (volume,'تأكيد الحجم','الحجم أقل من 1.2 ضعف متوسطه'), (pullback or breakout,'تأكيد الارتداد أو الاختراق','انتظار ارتداد EMA20 أو اختراق آخر 12 شمعة'),
             (stop > 0 and (target/last[4]-1) >= .004,'المساحة بعد التكاليف','المساحة السعرية لا تغطي حد التكلفة')]
    # Display proximity only: execution still requires the unchanged Boolean gates.
    def proximity(value):
        return max(0., min(.999, float(value))) if math.isfinite(float(value)) else 0.
    unit = max(atr, last[4] * 1e-8)
    near15 = min(proximity(1+(ema(closed15,20)-ema(closed15,50))/(2*unit)),
                 proximity(1+(closed15[-1]-ema(closed15,20))/(2*unit))) if len(closed15)>=50 else 0.
    average_volume = sum(r[5] for r in rows[-21:-1])/20
    near_volume = proximity(last[5]/(average_volume*1.2)) if average_volume>0 else 0.
    near_breakout = proximity(1-max(0.,max(r[2] for r in rows[-13:-1])-last[4])/(2*unit))
    near_pullback = proximity(1-max(0.,ema(close,20)-last[4])/(2*unit)) if prev[4]<=ema(close[:-1],20) else 0.
    partial = [near15, proximity(1+(ema(close,20)-ema(close,50))/(2*unit)), near_volume,
               max(near_breakout, near_pullback), proximity((target/last[4]-1)/.004) if stop>0 else 0.]
    checks = [dict(label=label, passed=bool(ok), detail='مكتمل' if ok else text,
                   progress_pct=round((1. if ok else partial[i])*100,2)) for i,(ok,label,text) in enumerate(gates)]
    reasons = [text for ok,label,text in gates if not ok]
    return dict(ready=not reasons, reasons=reasons, timestamp=last[0], price=last[4], stop_loss=stop,
                take_profit_1=target, setup='breakout' if breakout else 'pullback', atr=atr,
                checks=checks, readiness_pct=sum(bool(ok) for ok,label,text in gates)/len(gates)*100,
                technical_progress_pct=round(min(99.9 if reasons else 100.,sum(c['progress_pct'] for c in checks)/len(checks)),2),
                completed_conditions=sum(c['passed'] for c in checks), total_conditions=len(checks),
                breakout_distance_pct=max(0.,max(r[2] for r in rows[-13:-1])/last[4]-1)*100,
                ema20_distance_pct=(last[4]/ema(close,20)-1)*100,
                volume_ratio=last[5]/(sum(r[5] for r in rows[-21:-1])/20) if sum(r[5] for r in rows[-21:-1])>0 else None)


class PaperFive(PaperTrial):
    def snapshot(self):
        result = super().snapshot()
        result['server_now_ms'] = int(datetime.now(timezone.utc).timestamp()*1e3)
        result['next_candle_close_ms'] = (result['server_now_ms']//STEP+1)*STEP
        result['settings'].update(timeframe='5m', strategy='trend_volume_v1', engine='deterministic_rules', polling_seconds=10,
            readiness_model='technical_proximity_v2', time_exit_minutes=60, cooldown_minutes=15, market_source='binance_spot_mainnet')
        return result

    def evaluate_signal(self, rows, at_ms):
        return evaluate(rows, at_ms)

    def consider_five(self, symbol, rows, book, market, precision, at_ms=None):
        at_ms = at_ms if at_ms is not None else int(datetime.now(timezone.utc).timestamp()*1e3)
        decision = self.evaluate_signal(rows, at_ms)
        candidate = dict(symbol=symbol, at=now(), **decision, status='ready' if decision['ready'] else 'waiting', block_reason=None)
        self.state['candidates'][symbol] = candidate
        if not decision['ready'] or self.state['position']:
            return
        try:
            bid, ask = self.quote(book)
            if abs(ask/decision['price']-1) > .003: raise ValueError('ابتعد السعر عن إغلاق الإشارة')
            if (ask-bid)/ask > .0005: raise ValueError('فارق الأسعار مرتفع')
            if not market.get('active') or not market.get('spot'): raise ValueError('السوق غير متاح')
            if self.state['daily_pnl'] <= -.75: raise ValueError('حد الخسارة اليومية')
            if self.state['seen'].get(symbol+':entry') == str(decision['timestamp']): raise ValueError('الإشارة عولجت سابقًا')
            if self.state['trades']:
                last = self.state['trades'][-1]
                if at_ms - last.get('closed_ms', 0) < 15*60*1e3: raise ValueError('فترة تهدئة بعد آخر صفقة')
            stop, target = decision['stop_loss'], decision['take_profit_1']
            if not stop < ask < target: raise ValueError('نطاق الحماية غير صالح')
            upper = min(10., self.state['cash']) / (ask*(1+self.slippage)*(1+self.fee))
            self.fill(book['asks'], upper)
            lower = 0.
            for _ in range(40):
                q = (lower+upper)/2
                entry = self.fill(book['asks'],q)*(1+self.slippage)
                cost = entry*q*(1+self.fee)
                risk = cost-stop*q*(1-self.slippage)*(1-self.fee)
                if cost <= min(10.,self.state['cash']) and 0 < risk <= .25: lower=q
                else: upper=q
            q = positive(float(precision(lower)))
            vwap = self.fill(book['asks'],q)
            entry = vwap*(1+self.slippage)
            cost = entry*q*(1+self.fee)
            risk = cost-stop*q*(1-self.slippage)*(1-self.fee)
            reward = target*q*(1-self.slippage)*(1-self.fee)-cost
            if cost > min(10.,self.state['cash'])+1e-9 or risk > .25+1e-9 or risk <= 0 or reward < 1.2*risk: raise ValueError('العائد الصافي أو حجم المخاطرة غير مناسب')
            for name,value in [('amount',q),('cost',q*entry)]:
                bounds=(market.get('limits') or {}).get(name) or {}
                if bounds.get('min') is not None and value < bounds['min']: raise ValueError('حجم أقل من حد الزوج')
                if bounds.get('max') is not None and value > bounds['max']: raise ValueError('حجم أعلى من حد الزوج')
            mark=self.fill(book['bids'],q)*(1-self.slippage)
            candidate.update(quantity=q,cost=cost,risk=risk,net_reward=reward,simulated_entry=entry)
            if not self.state['auto_paper']: return
            self.state['position']=dict(symbol=symbol,entry_price=entry,quantity=q,cost=cost,mark=mark,
                unrealized_pnl=q*mark*(1-self.fee)-cost,stop_loss=stop,take_profit_1=target,take_profit_2=None,
                opened_at=now(),opened_ms=at_ms,candle_timestamp=decision['timestamp'],setup=decision['setup'],
                entry_fee=q*entry*self.fee,entry_slippage_cost=q*(entry-vwap),entry_depth_cost=q*(vwap-ask),execution_model='live_order_book_v2')
            self.state['cash']-=cost
            self.state['seen'][symbol+':entry']=str(decision['timestamp'])
            self.event('opened',f'🧪 5m • دخول افتراضي {symbol} عند {entry:.6g}')
        except (ValueError,TypeError,KeyError) as error:
            candidate.update(status='blocked',block_reason=str(error))

    def update_exit(self, symbol, book, at_ms):
        pos=self.state['position']
        if not pos or pos['symbol'] != symbol: return
        timed=at_ms-pos['opened_ms'] >= 60*60*1e3
        bid,_=self.quote(book)
        # Reuse cost-accounted exits; time stop uses current bid, never the target price.
        original=pos['take_profit_1']
        if timed and bid > pos['stop_loss']: pos['take_profit_1']=min(original,bid)
        events=self.mark_position(symbol,book)
        if self.state['position']: pos['take_profit_1']=original
        elif events:
            trade=self.state['trades'][-1]
            trade['closed_ms']=at_ms
            if timed and bid < original and bid > pos['stop_loss']: trade['reason']='time_exit'
