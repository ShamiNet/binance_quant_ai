"""A persistent virtual wallet. This module has no exchange execution dependency."""
import copy
import json
import math
import sqlite3
from contextlib import closing
from datetime import datetime, timezone


def now():
    return datetime.now(timezone.utc).isoformat()


def positive(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError('Invalid market value')
    return value


class PaperTrial:
    symbols = ('BTC/USDT', 'ETH/USDT', 'SOL/USDT')
    fee = 1e-3
    slippage = 5e-4

    def __init__(self, path):
        self.path = str(path)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('CREATE TABLE IF NOT EXISTS paper_trial (id INTEGER PRIMARY KEY, payload TEXT NOT NULL)')
            row = db.execute('SELECT payload FROM paper_trial WHERE id = 1').fetchone()
        self.state = json.loads(row[0]) if row else dict(
            monitoring=False, auto_paper=False, telegram=False, cash=25.,
            position=None, trades=[], events=[], candidates={}, seen={},
            day=now()[:10], daily_pnl=0., last_cycle=None, error=None)

    def save(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('INSERT OR REPLACE INTO paper_trial VALUES (1, ?)',
                       (json.dumps(self.state, allow_nan=False),))

    def snapshot(self):
        result = copy.deepcopy(self.state)
        result['settings'] = dict(budget=25., timeframe='15m', symbols=self.symbols,
                                  max_trade=10., risk_limit=.25, daily_loss_limit=.75,
                                  fee_pct=self.fee * 1e2, slippage_pct=self.slippage * 1e2,
                                  max_spread_pct=.05, exit_policy='full_at_tp1', mode='paper')
        pos = result['position']
        result['equity'] = result['cash'] + (pos['quantity'] * pos['mark'] * (1 - self.fee) if pos else 0)
        return result

    def event(self, kind, message):
        event = dict(at=now(), kind=kind, message=message)
        self.state['events'] = (self.state['events'] + [event])[-75:]
        return event

    def configure(self, monitoring, auto_paper, telegram):
        if not monitoring and self.state['position']:
            raise ValueError('توجد صفقة افتراضية مفتوحة؛ أوقف الدخول الآلي واترك المتابعة حتى إغلاقها.')
        self.state.update(monitoring=monitoring, auto_paper=auto_paper, telegram=telegram)
        self.save()

    @staticmethod
    def quote(book):
        bids, asks = book.get('bids') or [], book.get('asks') or []
        if not bids or not asks:
            raise ValueError('دفتر الأوامر غير متاح')
        bid, ask = positive(bids[0][0]), positive(asks[0][0])
        if ask < bid:
            raise ValueError('Invalid spread')
        return bid, ask

    @staticmethod
    def fill(levels, quantity):
        remaining, total = quantity, 0.
        for price, size, *_ in levels:
            price, size = positive(price), positive(size)
            take = min(remaining, size)
            total += take * price
            remaining -= take
            if remaining <= quantity * 1e-9:
                return total / quantity
        raise ValueError('عمق دفتر الأوامر غير كافٍ لحجم الصفقة')

    def mark_position(self, symbol, book):
        pos = self.state['position']
        if not pos or pos['symbol'] != symbol:
            return []
        bid, _ = self.quote(book)
        exit_price = self.fill(book['bids'], pos['quantity']) * (1 - self.slippage)
        pos['mark'] = exit_price
        pos['unrealized_pnl'] = pos['quantity'] * exit_price * (1 - self.fee) - pos['cost']
        reason = 'stop_loss' if bid <= pos['stop_loss'] else 'target_1' if bid >= pos['take_profit_1'] else None
        if not reason:
            return []
        proceeds = pos['quantity'] * exit_price * (1 - self.fee)
        pnl = proceeds - pos['cost']
        self.state['cash'] += proceeds
        self.state['daily_pnl'] += pnl
        self.state['trades'] = (self.state['trades'] + [dict(
            **pos, exit_price=exit_price, closed_at=now(), reason=reason, pnl=pnl)])[-75:]
        self.state['position'] = None
        return [self.event('closed', f'محاكاة: إغلاق {symbol} | النتيجة الصافية {pnl:.4f}$ | {reason}')]

    def consider(self, report, book, market, precision):
        symbol = report['symbol']
        if symbol not in self.symbols:
            raise ValueError('Unsupported trial symbol')
        bid, ask = self.quote(book)
        advisory = report.get('trade_advisory') or {}
        action = advisory.get('action')
        target_price = advisory.get('target_price')
        distance = abs(ask / target_price - 1) if isinstance(target_price, (int, float)) and target_price > 0 else None
        early = (action in {'BUY_ZONE_READY', 'WAIT_BUY_PULLBACK', 'WAIT_BUY_BREAKOUT'}
                 and distance is not None and distance <= 3e-3)
        stamp = (report.get('candles') or [{}])[-1].get('timestamp')
        fresh = isinstance(stamp, (int, float)) and 15 * 60 <= datetime.now(timezone.utc).timestamp() - stamp / 1e3 < 31 * 60
        ready = (action == 'BUY_NOW' and report.get('signal') == 'BUY'
                 and report.get('model_loaded') is True and fresh
                 and not (report.get('expert_filters') or {}).get('anti_top_blocked', True))
        events = []
        status = 'ready' if ready else 'approaching' if early else 'waiting'
        candidate = dict(symbol=symbol, status=status, at=now(), price=ask,
                         entry_price=report.get('entry_price'), stop_loss=report.get('stop_loss'),
                         take_profit_1=report.get('take_profit_1'), take_profit_2=report.get('take_profit_2'),
                         ai_confidence=report.get('ai_confidence'), ai_threshold=report.get('ai_threshold'),
                         rationale=advisory.get('rationale'), block_reason=None,
                         trigger_price=target_price, distance_pct=distance * 1e2 if distance is not None else None)
        self.state['candidates'][symbol] = candidate
        key = f'{status}:{stamp}'
        if status != 'waiting' and self.state['seen'].get(symbol) != key:
            message = 'إشارة مكتملة؛ جارٍ فحص تكلفة التنفيذ.' if ready else 'اقتراب فرصة محتملة؛ لم تكتمل شروط الدخول.'
            events.append(self.event(status, f'محاكاة {symbol}: {message}\nالدخول المرجعي {candidate["entry_price"]} | الوقف {candidate["stop_loss"]} | الهدف الأول {candidate["take_profit_1"]} | الهدف الثاني {candidate["take_profit_2"]}\nثقة النموذج {candidate["ai_confidence"]}% | العتبة {candidate["ai_threshold"]}%'))
            self.state['seen'][symbol] = key
        if not ready:
            return events
        try:
            stop, target = positive(report['stop_loss']), positive(report['take_profit_1'])
            if not stop < ask < target:
                raise ValueError('السعر تجاوز نطاق الدخول الصالح')
            if (ask - bid) / ask > 5e-4:
                raise ValueError('فارق الشراء والبيع أعلى من حد التجربة')
            if abs(ask / positive(report['entry_price']) - 1) > 3e-3:
                raise ValueError('ابتعد السعر عن الدخول المرجعي؛ لا تطارد الحركة')
            if not market.get('active') or not market.get('spot'):
                raise ValueError('السوق الفوري غير متاح')
            unit_cost = ask * (1 + self.slippage) * (1 + self.fee)
            unit_risk = unit_cost - stop * (1 - self.slippage) * (1 - self.fee)
            quantity = float(precision(min(10. / unit_cost, self.state['cash'] / unit_cost, .25 / unit_risk)))
            quantity = positive(quantity)
            entry = self.fill(book['asks'], quantity) * (1 + self.slippage)
            cost = entry * quantity * (1 + self.fee)
            risk = cost - stop * quantity * (1 - self.slippage) * (1 - self.fee)
            reward = target * quantity * (1 - self.slippage) * (1 - self.fee) - cost
            limits = market.get('limits') or {}
            for name, value in (('amount', quantity), ('cost', entry * quantity)):
                bounds = limits.get(name) or {}
                if bounds.get('min') is not None and value < bounds['min']:
                    raise ValueError('حجم الصفقة أقل من الحد الأدنى للزوج')
                if bounds.get('max') is not None and value > bounds['max']:
                    raise ValueError('حجم الصفقة يتجاوز حد الزوج')
            if risk <= 0 or risk > .25 + 1e-9 or cost > min(10., self.state['cash']) + 1e-9:
                raise ValueError('الحجم يتجاوز الرصيد أو حد المخاطرة')
            if reward < risk:
                raise ValueError('العائد الصافي المقدر أقل من المخاطرة بعد التكاليف')
            candidate.update(quantity=quantity, simulated_entry=entry, cost=cost, risk=risk, net_reward=reward)
            if self.state['daily_pnl'] <= -.75:
                raise ValueError('بلغت التجربة حد الخسارة اليومي؛ الدخول متوقف')
            if self.state['position']:
                raise ValueError('توجد صفقة افتراضية مفتوحة بالفعل')
            if self.state['seen'].get(symbol + ':entry') == str(stamp):
                raise ValueError('عولجت إشارة هذه الشمعة سابقًا')
            if self.state['auto_paper']:
                self.state['cash'] -= cost
                self.state['position'] = dict(symbol=symbol, entry_price=entry, quantity=quantity,
                    cost=cost, mark=bid, stop_loss=stop, take_profit_1=target,
                    take_profit_2=report.get('take_profit_2'), opened_at=now(),
                    ai_confidence=report.get('ai_confidence'), ai_threshold=report.get('ai_threshold'),
                    candle_timestamp=stamp, strategy_revision=report.get('strategy_revision'))
                self.state['seen'][symbol + ':entry'] = str(stamp)
                events.append(self.event('opened', f'محاكاة: دخول {symbol} عند {entry:.7g} | الكمية {quantity:.7g} | الوقف {stop:.7g} | الهدف {target:.7g} | المخاطرة {risk:.4f}$'))
        except (ValueError, TypeError, KeyError) as exc:
            candidate['block_reason'] = str(exc)
        return events
