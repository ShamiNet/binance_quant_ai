"""Per-side assumptions for paper execution and pre-trade risk estimates."""
FEE = 0.001
SLIPPAGE = 0.0005


def close_cost_basis(snapshot, quantity):
    """Use actual net-unit acquisition cost when available; flag legacy estimates."""
    import math
    unit = snapshot.get('entry_unit_cost_usdt')
    if unit is None:
        return quantity * float(snapshot['entry_price']), 'guard_entry_before_fees', False
    unit = float(unit)
    if not math.isfinite(unit) or unit <= 0:
        raise ValueError('Invalid recorded entry unit cost')
    verified = snapshot.get('entry_cost_verified') is True and (
        snapshot.get('order_result') or {}).get('costs_verified') is True
    return quantity * unit, 'net_verified_costs' if verified else 'entry_cost_exit_unverified', verified
