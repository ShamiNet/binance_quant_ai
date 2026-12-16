"""Frozen challenger rules, separate paper wallets, no live trading capability."""
from execution.paper_five import PaperFive, evaluate, ema, STEP


def evaluate_challenger(rows, at_ms, mode):
    if mode not in {'pullback_v2','breakout_v2'}: raise ValueError('Unknown comparison mode')
    base=evaluate(rows,at_ms)
    if 'timestamp' not in base: return base
    closed=[r for r in rows if r[0]+STEP<=at_ms][-300:]
    closes=[r[4] for r in closed];last=closed[-1];atr=base['atr'];price=last[4]
    avgvol=sum(r[5] for r in closed[-21:-1])/20
    ratio=last[5]/avgvol if avgvol>0 else 0.
    noise=sum(abs(closes[i]-closes[i-1]) for i in range(len(closes)-23,len(closes)))
    efficiency=abs(closes[-1]-closes[-24])/noise if noise>0 else 0.
    e20,e50=ema(closes,20),ema(closes,50)
    regime='bearish' if price<e50 and e20<e50 else 'ranging' if efficiency<.2 else 'trending'
    higher=base['checks'][0]['passed']
    if mode=='pullback_v2':
        trigger=last[3]<=e20+.25*atr and price>e20 and price>last[1] and price>closed[-2][4]
        volume_ok=ratio>=1.05
        stop=price-1.1*atr;target=price+1.8*(price-stop)
        trigger_label='ارتداد صاعد مؤكد قرب EMA20'
    else:
        resistance=max(r[2] for r in closed[-21:-1])
        span=last[2]-last[3]
        trigger=price>resistance+.05*atr and span>0 and (price-last[3])/span>=.65
        volume_ok=ratio>=1.5
        stop=price-1.3*atr;target=price+2.2*(price-stop)
        trigger_label='اختراق 20 شمعة بحجم وإغلاق قوي'
    # Historical overhead resistance limits reward; never uses future bars.
    overhead=[r[2] for r in closed[-49:-1] if r[2]>price+.2*atr]
    if overhead: target=min(target,min(overhead)-.1*atr)
    gates=[(regime=='trending','حالة سوق اتجاهية'),(higher,'اتجاه 15 دقيقة'),(e20>e50 and price>e20,'توافق اتجاه 5 دقائق'),
           (volume_ok,'تأكيد الحجم'),(trigger,trigger_label),(atr>0 and atr/price<=.025,'تذبذب قابل للتنفيذ'),
           (stop>0 and target/price-1>=.004,'مساحة إلى المقاومة بعد التكاليف')]
    checks=[dict(label=label,passed=bool(ok),detail='مكتمل' if ok else 'غير مكتمل') for ok,label in gates]
    return dict(base,ready=all(ok for ok,label in gates),checks=checks,reasons=[label for ok,label in gates if not ok],
                readiness_pct=sum(bool(ok) for ok,label in gates)/len(gates)*100,stop_loss=stop,take_profit_1=target,
                regime=regime,efficiency=efficiency,setup=mode,volume_ratio=ratio,strategy_version=mode,
                breakout_distance_pct=max(0.,(max(r[2] for r in closed[-21:-1])+.05*atr)/price-1)*100 if mode=='breakout_v2' else base['breakout_distance_pct'])


class ComparisonFive(PaperFive):
    def __init__(self,path,mode):
        self.mode=mode
        super().__init__(path)
    def evaluate_signal(self,rows,at_ms):return evaluate_challenger(rows,at_ms,self.mode)
    def snapshot(self):
        result=super().snapshot()
        result['settings'].update(strategy=self.mode,comparison_only=True)
        return result
