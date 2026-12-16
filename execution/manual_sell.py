"""Idempotent manual sale and read-only recovery, coordinated with PositionGuard."""
import copy
import math
from execution.guard_close import finalize_guard_close


class ManualSellUncertain(RuntimeError):
    pass


class ManualSellService:
    def __init__(self, ledger, manager, executor_factory):
        self.ledger,self.manager,self.executor_factory=ledger,manager,executor_factory

    def _response(self, intent):
        if intent['phase']=='empty':return dict(status='confirmed_empty',request_id=intent['request_id'])
        pos=self.manager.positions.get(intent['symbol'])
        request=(pos or {}).get('close_request') or {}
        if intent['phase']=='resolved' and request.get('manual_request_id')==intent['request_id']:
            if not request.get('booked'):raise ManualSellUncertain('Guard completion not confirmed')
            original=copy.deepcopy(pos)
            pos['status']='ACTIVE';pos.pop('close_request',None)
            if not self.manager._save_state():
                self.manager.positions[intent['symbol']]=original
                raise ManualSellUncertain('Remaining protection could not be reactivated')
        return dict(intent['receipt'],request_id=intent['request_id'],
                    ledger_id=intent['ledger_id'] or self.ledger.manual_sell_guard_close(intent['request_id']),
                    settlement_status='recorded')

    def _restore_guard(self, intent):
        symbol=intent['symbol'];before=intent['plan']['guard']
        if before is None:return
        current=self.manager.positions.get(symbol)
        if (current is None or (current.get('close_request') or {}).get('manual_request_id')!=intent['request_id']):
            raise RuntimeError('Guard identity changed; review required')
        original=copy.deepcopy(current)
        self.manager.positions[symbol]=copy.deepcopy(before)
        if not self.manager._save_state():
            self.manager.positions[symbol]=original
            raise RuntimeError('Guard restore persistence failed')

    def _complete(self, request_id):
        intent=self.ledger.manual_sell(request_id)
        result=intent['receipt'];symbol=intent['symbol'];plan=intent['plan']
        if (not result or result.get('symbol')!=symbol or result.get('side')!='SELL'
                or result.get('status')!='executed' or result.get('costs_verified') is not True
                or not math.isfinite(float(result['filled_qty'])) or not 0<float(result['filled_qty'])<=plan['quantity']):
            raise ManualSellUncertain('Unconfirmed manual sale evidence')
        if plan['guard'] is None:
            self.ledger.book_unprotected_manual_sell(request_id)
        else:
            pos=self.manager.positions.get(symbol)
            request=(pos or {}).get('close_request') or {}
            if request.get('manual_request_id')==request_id and not request.get('booked'):
                prior=copy.deepcopy(pos)
                pos['status']='CLOSING'
                pos['pending_close']=dict(reason='MANUAL_SELL',trigger_price=plan['trigger_price'],order_result=result)
                if not self.manager._save_state():
                    self.manager.positions[symbol]=prior
                    raise ManualSellUncertain('Sell evidence could not be saved to guard')
                try:
                    finalize_guard_close(self.manager,symbol,pos,ledger=self.ledger)
                    if symbol in self.manager.positions:
                        self.manager.positions[symbol]['status']='CLOSURE_REVIEW'
                        self.manager.positions[symbol]['close_request']=dict(prior['close_request'],booked=True)
                    if not self.manager._save_state():raise RuntimeError('Remaining guard state not saved')
                except BaseException:
                    self.manager.positions[symbol]=prior
                    raise
            else:
                expected=plan['guard']['quantity']-result['filled_qty']
                same=(pos is not None and pos.get('created_at')==plan['guard'].get('created_at')
                      and math.isclose(pos['quantity'],expected,rel_tol=1e-8,abs_tol=1e-8))
                if (self.ledger.manual_sell_guard_close(request_id) is None
                        or not (same if expected>1e-8 else pos is None)):
                    raise ManualSellUncertain('Guard completion requires reconciliation')
            self.ledger.finish_manual_sell(request_id,'resolved')
        return self._response(self.ledger.manual_sell(request_id))

    async def execute(self, symbol, quantity, request_id):
        async with self.manager._evaluation_lock:
            previous=self.ledger.manual_sell(request_id)
            if previous:
                if previous['symbol']!=symbol or previous['plan']['requested_quantity']!=quantity:
                    raise ValueError('Request id was already used for different sale parameters')
                if previous['phase'] in ('resolved','empty'):return self._response(previous)
                raise ManualSellUncertain('Sale already submitted; reconcile without reselling')
            guard=self.manager.positions.get(symbol)
            if guard and guard.get('status')!='ACTIVE':raise ManualSellUncertain('Guard is already closing')
            executor=self.executor_factory();reserved=filled=False
            try:
                portfolio=await executor.get_portfolio_holdings()
                holdings=[h for h in portfolio.get('holdings',[]) if h.get('symbol')==symbol]
                free=float(holdings[0]['free_qty']) if len(holdings)==1 else 0.
                qty=free if quantity is None else float(quantity)
                if not math.isfinite(free) or not math.isfinite(qty) or not 0<qty<=free:
                    raise ValueError('Invalid sale quantity or available balance')
                if guard and qty>guard['quantity']:raise ValueError('Sale exceeds guarded quantity')
                trigger=float(guard['last_price']) if guard else float(holdings[0].get('current_price') or 0.)
                if not math.isfinite(trigger) or trigger<=0:raise ValueError('Current sale price unavailable')
                plan=dict(requested_quantity=quantity,quantity=qty,guard=copy.deepcopy(guard),trigger_price=trigger)
                self.ledger.reserve_manual_sell(request_id,symbol,plan);reserved=True
                if guard:
                    guard['status']='CLOSING'
                    guard['close_request']=dict(client_order_id='ers'+request_id,manual_request_id=request_id,
                        reason='MANUAL_SELL',quantity=qty,trigger_price=trigger)
                    if not self.manager._save_state():raise RuntimeError('Guard reservation persistence failed')
                result=await executor.execute_market_sell(symbol=symbol,quantity=qty,confirmed=True,
                                                         client_order_id='ers'+request_id)
                filled=True
                self.ledger.save_manual_sell_receipt(request_id,result)
                return self._complete(request_id)
            except BaseException as error:
                if reserved:
                    if filled or getattr(executor,'sell_submitted',None) is not False:
                        self.ledger.manual_sell_uncertain(request_id)
                    else:
                        try:
                            self._restore_guard(self.ledger.manual_sell(request_id))
                            self.ledger.finish_manual_sell(request_id,'failed')
                        except Exception:
                            self.ledger.manual_sell_uncertain(request_id)
                    if isinstance(error,Exception):raise ManualSellUncertain('Sale requires reconciliation') from error
                raise
            finally:
                try:await executor.close()
                except Exception:pass

    async def reconcile(self, request_id):
        async with self.manager._evaluation_lock:
            intent=self.ledger.manual_sell(request_id)
            if intent is None:raise ValueError('Unknown sale request id')
            if intent['phase'] in ('resolved','empty'):return self._response(intent)
            if intent['phase']=='failed':raise ValueError('Sale failed before submission')
            if intent['receipt'] is None:
                executor=self.executor_factory()
                try:result=await executor.lookup_sell(intent['symbol'],'ers'+request_id)
                finally:
                    try:await executor.close()
                    except Exception:pass
                if result['status']=='confirmed_empty':
                    self._restore_guard(intent)
                    self.ledger.finish_manual_sell(request_id,'empty')
                    return self._response(self.ledger.manual_sell(request_id))
                self.ledger.save_manual_sell_receipt(request_id,result)
            return self._complete(request_id)
