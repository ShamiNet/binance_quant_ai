"""A persistent virtual wallet. This module has no exchange execution dependency."""
import copy
from backtest.metrics import performance_summary
import json
import math
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from execution.costs import FEE, SLIPPAGE
from analysis.decision_contract import valid_mtf, passes_mtf


def now():
    return datetime.now(timezone.utc).isoformat()


def positive(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError('Invalid market value')
    return value


def display_number(value, digits=None):
    try:
        value = float(value)
        if not math.isfinite(value):
            return '—'
        digits = digits if digits is not None else (2 if abs(value) >= 1e3 else 4 if abs(value) >= 1 else 8)
        return f'{value:,.{digits}f}'.rstrip('0').rstrip('.') if digits else f'{value:,.0f}'
    except (ValueError, TypeError):
        return '—'


def entry_price_evidence(reference, ask, received_at):
    try:
        reference, ask = positive(reference), positive(ask)
    except (ValueError,TypeError):
        return {}
    drift = (ask / reference - 1) * 1e2
    return dict(reference_entry_price=reference, market_ask=ask, market_checked_at=received_at,
                entry_drift_pct=drift, entry_drift_abs_pct=abs(drift),
                allowed_entry_low=reference*(1-3e-3),allowed_entry_high=reference*(1+3e-3),
                entry_drift_limit_pct=.3)


def paper_alert(symbol, message, data):
    return '\n'.join([
        f'🧪 محاكاة السوق الحقيقي • {symbol}',
        '⏱ الفريم: 15 دقيقة',
        f'🔔 {message}',
        '━━━━━━━━━━━━━━',
        f'📍 الدخول المرجعي: {display_number(data.get("reference_entry_price",data.get("entry_price")))} USDT',
        *([f'💵 سعر السوق وقت الفحص (أفضل عرض بيع للشراء): {display_number(data["market_ask"],8)} USDT',
           f'🕒 وقت لقطة السوق UTC: {data["market_checked_at"]}',
           f'📏 الفرق عن المرجع: {data["entry_drift_pct"]:+.6f}% ({"أعلى" if data["entry_drift_pct"]>0 else "أقل" if data["entry_drift_pct"]<0 else "مطابق"})',
           f'↔️ نطاق شرط الانحراف ±0.3%: {display_number(data["allowed_entry_low"],8)} إلى {display_number(data["allowed_entry_high"],8)} USDT',
           'ℹ️ الدخول يشترط أيضًا بقاء السعر بين الوقف والهدف واجتياز فحوص السيولة والتكلفة والمخاطرة.'] if data.get('market_ask') is not None else []),
        *([f'🟢 سعر التنفيذ الافتراضي مع الانزلاق: {display_number(data["simulated_entry"],8)} USDT'] if data.get('simulated_entry') is not None else []),
        f'🛑 وقف الخسارة: {display_number(data.get("stop_loss"))} USDT',
        f'🎯 الهدف الأول: {display_number(data.get("take_profit_1"))} USDT',
        f'🚩 الهدف الثاني (مرجعي): {display_number(data.get("take_profit_2"))} USDT',
        '━━━━━━━━━━━━━━',
        f'🧠 ثقة النموذج: {display_number(data.get("ai_confidence"), 2)}%',
        f'⚖️ عتبة القبول: {display_number(data.get("ai_threshold"), 2)}%',
        '📋 شروط الدخول:',
        *[f'{"✅" if check["passed"] else "⏳"} {check["label"]}: {check["detail"]}' for check in data.get('entry_checks', [])],
        *([f'🚫 مانع التنفيذ: {data["block_reason"]}'] if data.get('block_reason') else []),
        *([f'📝 تفسير المستشار: {str(data["rationale"])[:450]}'] if data.get('rationale') else []),
        '💡 الثقة ليست ضمانًا للربح • أموال افتراضية فقط',
    ])


class PaperTrial:
    symbols = ('BTC/USDT', 'ETH/USDT', 'SOL/USDT')
    fee = FEE
    slippage = SLIPPAGE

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
        result['server_now_ms'] = int(datetime.now(timezone.utc).timestamp()*1e3)
        period=15*60*int(1e3)
        result['next_candle_close_ms'] = (result['server_now_ms']//period+1)*period
        result['settings'] = dict(budget=25., timeframe='15m', symbols=self.symbols,
                                  max_trade=10., risk_limit=.25, daily_loss_limit=.75,
                                  fee_pct=self.fee * 1e2, slippage_pct=self.slippage * 1e2,
                                  max_spread_pct=.05, exit_policy='full_at_tp1', mode='paper',
                                  market_source='binance_spot_mainnet', execution_model='live_order_book_v2',
                                  fee_basis='assumed_per_side_usdt', polling_seconds=30,
                                  entry_diagnostics='v1', approach_alert_cooldown_minutes=15, alert_requires_quality=True)
        pos = result['position']
        result['equity'] = result['cash'] + (pos['quantity'] * pos['mark'] * (1 - self.fee) if pos else 0)
        trades = result['trades']
        for trade in trades:
            self.trade_costs(trade)
        net = sum(trade['pnl'] for trade in trades)
        result['performance'] = dict(closed_trades=len(trades),
            wins=sum(trade['pnl'] > 0 for trade in trades),
            realized_pnl=net, fees=sum(trade['total_fees'] for trade in trades),
            slippage_cost=sum(trade['total_slippage_cost'] for trade in trades),
            depth_cost=sum(trade['total_depth_cost'] for trade in trades),
            gross_pnl=sum(trade['gross_pnl'] for trade in trades),
            equity_change=result['equity'] - 25., scope='retained_trades_max_75')
        result['performance_summary'] = dict(performance_summary(trades), scope='retained_trades_max_75',
                                             equity_history_warning='Full marked equity curve is not recorded.')
        return result

    def trade_costs(self, trade):
        # Legacy fills can recover the paid entry fee from stored cost/quantity.
        qty = trade['quantity']
        entry_notional = trade['entry_price'] * qty
        exit_notional = trade['exit_price'] * qty
        entry_fee = trade.get('entry_fee', trade['cost'] - entry_notional)
        exit_fee = trade.get('exit_fee', exit_notional * self.fee)
        trade.update(entry_fee=entry_fee, exit_fee=exit_fee,
            total_fees=entry_fee + exit_fee, gross_pnl=exit_notional - entry_notional,
            total_slippage_cost=trade.get('entry_slippage_cost', 0.) + trade.get('exit_slippage_cost', 0.),
            total_depth_cost=trade.get('entry_depth_cost', 0.) + trade.get('exit_depth_cost', 0.),
            cost_breakdown_complete=trade.get('execution_model') == 'live_order_book_v2')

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
        exit_vwap = self.fill(book['bids'], pos['quantity'])
        exit_price = exit_vwap * (1 - self.slippage)
        pos['mark'] = exit_price
        pos['unrealized_pnl'] = pos['quantity'] * exit_price * (1 - self.fee) - pos['cost']
        reason = 'stop_loss' if bid <= pos['stop_loss'] else 'target_1' if bid >= pos['take_profit_1'] else None
        if not reason:
            return []
        proceeds = pos['quantity'] * exit_price * (1 - self.fee)
        pnl = proceeds - pos['cost']
        self.state['cash'] += proceeds
        self.state['daily_pnl'] += pnl
        trade = dict(**pos, exit_price=exit_price, closed_at=now(), reason=reason, pnl=pnl,
            exit_reference_bid=bid, exit_book_vwap=exit_vwap,
            exit_fee=pos['quantity'] * exit_price * self.fee,
            exit_slippage_cost=pos['quantity'] * (exit_vwap - exit_price),
            exit_depth_cost=pos['quantity'] * (bid - exit_vwap),
            exit_market_at=book.get('received_at', now()))
        self.trade_costs(trade)
        self.state['trades'] = (self.state['trades'] + [trade])[-75:]
        self.state['position'] = None
        label = '🛑 وقف الخسارة' if reason == 'stop_loss' else '🎯 الهدف الأول'
        return [self.event('closed', f'🏁 إغلاق صفقة افتراضية • {symbol}\n{label}\n📍 سعر الخروج: {display_number(exit_price)} USDT\n💵 النتيجة الصافية: {display_number(pnl, 4)} USDT\n🧾 تشمل رسوم الدخول والخروج والانزلاق\n🧪 أموال افتراضية فقط')]

    def consider(self, report, book, market, precision):
        symbol = report['symbol']
        if symbol not in self.symbols:
            raise ValueError('Unsupported trial symbol')
        bid, ask = self.quote(book)
        self.state.setdefault('market_quotes', {})[symbol] = dict(
            bid=bid, ask=ask, spread_pct=(ask - bid) / ask * 1e2,
            at=book.get('received_at', now()), source='binance_spot_mainnet')
        advisory = report.get('trade_advisory') or {}
        action = advisory.get('action')
        target_price = advisory.get('target_price')
        distance = abs(ask / target_price - 1) if isinstance(target_price, (int, float)) and target_price > 0 else None
        early = (action in {'BUY_ZONE_READY', 'WAIT_BUY_PULLBACK', 'WAIT_BUY_BREAKOUT'}
                 and distance is not None and distance <= 3e-3)
        stamp = (report.get('candles') or [{}])[-1].get('timestamp')
        fresh = isinstance(stamp, (int, float)) and 15 * 60 <= datetime.now(timezone.utc).timestamp() - stamp / 1e3 < 31 * 60
        confidence, threshold = report.get('ai_confidence'), report.get('ai_threshold')
        confidence_ok = all(isinstance(v, (int, float)) and math.isfinite(v) and 0 <= v <= 1e2
                            for v in (confidence, threshold)) and confidence >= threshold
        action_reason = {
            'BUY_NOW': 'المستشار يؤكد الدخول',
            'BUY_ZONE_READY': 'السعر في منطقة مراقبة؛ تأكيد الدخول لم يصدر',
            'WAIT_BUY_PULLBACK': 'انتظار ارتداد مؤكد من منطقة التراجع',
            'WAIT_BUY_BREAKOUT': 'انتظار تأكيد الاختراق',
        }.get(action, 'المستشار لا يوصي بالشراء الآن')
        filters = report.get('expert_filters') or {}
        def check(code, label, passed, success, failure):
            return dict(code=code, label=label, passed=bool(passed), detail=success if passed else failure)
        checks = [
            check('confidence', 'ثقة النموذج', confidence_ok, 'بلغت عتبة القبول', f'{display_number(confidence, 2)}% أقل من عتبة {display_number(threshold, 2)}%' if all(isinstance(v, (int, float)) and math.isfinite(v) for v in (confidence, threshold)) else 'بيانات الثقة أو العتبة غير متاحة'),
            check('model', 'النموذج', report.get('model_loaded') is True, 'نموذج الفريم جاهز', 'نموذج الفريم غير جاهز'),
            check('freshness', 'الشمعة المؤكدة', fresh, 'شمعة مغلقة حديثة', 'شمعة غير مغلقة أو قديمة أو توقيتها غير متاح'),
            check('anti_top', 'فلتر القمة', filters.get('anti_top_blocked', True) is False, 'لا يوجد حظر قمة',
                  ('حظر القمة: ' + '؛ '.join(str(reason) for reason in (filters.get('anti_top_reasons') or [])[:3])) if filters.get('anti_top_blocked') is True else 'تعذر تأكيد سلامة فلتر القمة'),
            check('signal', 'إشارة الاستراتيجية', report.get('signal') == 'BUY', 'إشارة شراء مكتملة',
                  f'لم تتكون إشارة شراء مكتملة؛ الإشارة الحالية {report.get("signal", "غير متاحة")}'),
            check('advisory', 'تأكيد المستشار', action == 'BUY_NOW', action_reason, action_reason),
        ]
        consensus = filters.get('mtf_consensus') or {}
        valid = valid_mtf(consensus)
        mtf = consensus.get('mtf_consensus_pct') if valid else None
        checks.append(check('mtf', 'إجماع الفريمات', passes_mtf(consensus, 52.),
                            'بلغ شرط المستشار 52%',
                            f'{display_number(mtf, 1)}%؛ أقل من شرط المستشار 52%' if valid
                            else 'بيانات إجماع الفريمات ناقصة أو غير صالحة'))
        ready = all(item['passed'] for item in checks)
        # Proximity alone is not a useful alert while the base quality gates fail.
        alert_eligible = all(item['passed'] for item in checks if item['code'] in {'confidence', 'model', 'freshness', 'anti_top'})
        events = []
        status = 'ready' if ready else 'approaching' if early else 'waiting'
        candidate = dict(symbol=symbol, status=status, at=now(), price=ask,
                         entry_price=report.get('entry_price'), stop_loss=report.get('stop_loss'),
                         take_profit_1=report.get('take_profit_1'), take_profit_2=report.get('take_profit_2'),
                         ai_confidence=report.get('ai_confidence'), ai_threshold=report.get('ai_threshold'),
                         rationale=advisory.get('rationale'), block_reason=None, entry_checks=checks,
                         pending_conditions=[item['detail'] for item in checks if not item['passed']],
                         alert_eligible=alert_eligible,
                         trigger_price=target_price, distance_pct=distance * 1e2 if distance is not None else None)
        candidate.update(entry_price_evidence(report.get('entry_price'),ask,book.get('received_at',now())))
        self.state['candidates'][symbol] = candidate
        if not ready:
            if early and alert_eligible:
                self.notify_candidate(candidate, stamp, events)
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
            upper = min(10. / unit_cost, self.state['cash'] / unit_cost, .25 / unit_risk)
            self.fill(book['asks'], upper)  # Reject insufficient visible depth rather than invent liquidity.
            lower = 0.
            for _ in range(40):
                quantity = (lower + upper) / 2
                trial_entry = self.fill(book['asks'], quantity) * (1 + self.slippage)
                trial_cost = trial_entry * quantity * (1 + self.fee)
                trial_risk = trial_cost - stop * quantity * (1 - self.slippage) * (1 - self.fee)
                if trial_cost <= min(10., self.state['cash']) and trial_risk <= .25:
                    lower = quantity
                else:
                    upper = quantity
            quantity = positive(float(precision(lower)))
            entry_vwap = self.fill(book['asks'], quantity)
            entry = entry_vwap * (1 + self.slippage)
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
            initial_mark = self.fill(book['bids'], quantity) * (1 - self.slippage)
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
                    cost=cost, mark=initial_mark,
                    entry_reference_ask=ask, entry_book_vwap=entry_vwap,
                    entry_fee=entry * quantity * self.fee,
                    entry_slippage_cost=quantity * (entry - entry_vwap),
                    entry_depth_cost=quantity * (entry_vwap - ask),
                    entry_market_at=book.get('received_at', now()),
                    fee_rate=self.fee, slippage_rate=self.slippage,
                    execution_model='live_order_book_v2', market_source='binance_spot_mainnet',
                    stop_loss=stop, take_profit_1=target,
                    take_profit_2=report.get('take_profit_2'), opened_at=now(),
                    ai_confidence=report.get('ai_confidence'), ai_threshold=report.get('ai_threshold'),
                    candle_timestamp=stamp, strategy_revision=report.get('strategy_revision'))
                position = self.state['position']
                position['unrealized_pnl'] = position['quantity'] * position['mark'] * (1 - self.fee) - cost
                self.state['seen'][symbol + ':entry'] = str(stamp)
                events.append(self.event('opened', paper_alert(symbol, '🟢 اكتملت الشروط وتم الشراء الافتراضي', dict(candidate, entry_price=entry)) + f'\n📦 الكمية: {display_number(quantity,8)}\n🧾 التكلفة مع الرسوم: {display_number(cost,4)} USDT'))
        except (ValueError, TypeError, KeyError) as exc:
            candidate['block_reason'] = str(exc)
            candidate['status'] = 'blocked'
        if not any(event['kind'] == 'opened' for event in events):
            self.notify_candidate(candidate, stamp, events)
        return events

    def notify_candidate(self, candidate, stamp, events):
        symbol, status = candidate['symbol'], candidate['status']
        key = f'{status}:{stamp}'
        if self.state['seen'].get(symbol) == key:
            return
        if status == 'approaching':
            current = datetime.now(timezone.utc).timestamp()
            last = self.state['seen'].get(symbol + ':approach_at', 0.)
            if isinstance(last, (int, float)) and current - last < 15 * 60:
                return
            self.state['seen'][symbol + ':approach_at'] = current
        message = ('منطقة سعرية قريبة؛ شروط الجودة الأساسية مجتازة، بانتظار التأكيد الموضح أدناه.' if status == 'approaching'
                   else 'إشارة مكتملة لكن التنفيذ الافتراضي محظور؛ السبب موضح أدناه.' if status == 'blocked'
                   else 'شروط الإشارة والتكلفة مجتازة؛ التنفيذ الافتراضي الآلي غير مفعّل.')
        events.append(self.event(status, paper_alert(symbol, message, candidate)))
        self.state['seen'][symbol] = key
