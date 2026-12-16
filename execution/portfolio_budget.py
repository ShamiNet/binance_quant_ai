"""Conservative account-wide Testnet budget, in addition to per-order sizing."""
import math
from execution.costs import FEE, SLIPPAGE

MAX_ALLOCATION = .25
MAX_PLANNED_RISK = .03


def validate_portfolio_budget(positions, free_balance, notional, price, stop):
    values = (free_balance, notional, price, stop)
    if not all(math.isfinite(v) and v > 0 for v in values) or stop >= price:
        raise ValueError('Invalid portfolio budget inputs')
    allocated = exposure = planned_risk = 0.
    for pos in positions.values():
        if pos.get('status') != 'ACTIVE':
            raise ValueError('Existing position requires reconciliation before a new buy')
        qty, entry, sl = map(float, (pos['quantity'], pos['entry_price'], pos['stop_loss']))
        unit = pos.get('entry_unit_cost_usdt')
        unit = float(unit) if unit is not None else entry*(1+FEE)
        mark = float(pos.get('last_price', entry))
        if not all(math.isfinite(v) and v > 0 for v in (qty, entry, sl, unit, mark)):
            raise ValueError('Existing exposure is unconfirmed')
        allocated += unit*qty
        # Ignore unrealized gains; include adverse marks when estimating equity.
        exposure += min(unit, mark*(1-SLIPPAGE)*(1-FEE))*qty
        planned_risk += max(0., unit-sl*(1-SLIPPAGE)*(1-FEE))*qty
    equity = free_balance+exposure
    quantity = notional/price
    new_cost = notional*(1+SLIPPAGE)*(1+FEE)
    new_risk = new_cost-stop*quantity*(1-SLIPPAGE)*(1-FEE)
    if new_cost > free_balance or allocated+new_cost > equity*MAX_ALLOCATION+1e-8:
        raise ValueError('Account-wide allocation or available funds exceeded')
    if new_risk <= 0 or planned_risk+new_risk > equity*MAX_PLANNED_RISK+1e-8:
        raise ValueError('Account-wide planned risk exceeded')
    return dict(conservative_equity=equity, allocation=allocated+new_cost,
                planned_risk=planned_risk+new_risk, max_allocation_fraction=MAX_ALLOCATION,
                max_planned_risk_fraction=MAX_PLANNED_RISK)
