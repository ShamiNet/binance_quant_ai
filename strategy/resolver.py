"""One lookup per evaluation; approved values override request defaults."""
from config.settings import settings
from storage.strategy_store import StrategyStore
from strategy.parameters import StrategyParams


def strategy_store():
    return StrategyStore(settings.base_dir / 'storage' / 'strategy_params.db')


def resolve_strategy(symbol, timeframe, defaults, store=None):
    confidence = defaults['min_ai_confidence']
    if 0 < confidence <= 1:
        confidence *= float(50 + 50)
    params = StrategyParams(symbol=symbol, timeframe=timeframe,
                            **(defaults | {'min_ai_confidence': confidence}))
    store = store if store is not None else strategy_store()
    approved = store.get(params.symbol, params.timeframe)
    return approved if approved is not None else params.model_dump() | dict(revision=0, source='default')


def protection_levels(entry, atr, params):
    stop = entry - params['sl_mult'] * atr
    target = entry + params['tp_mult'] * atr
    if atr <= 0 or stop <= 0 or not stop < entry < target:
        raise ValueError('Invalid Spot protection levels.')
    return stop, target, entry + (target - entry) * 1.6
