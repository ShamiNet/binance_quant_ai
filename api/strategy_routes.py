"""Read approved parameters; authenticated, version-checked explicit approval."""
import os
import secrets
from fastapi import APIRouter, Depends, Header, HTTPException, Request
from backtest.history import TIMEFRAMES
from storage.strategy_store import RevisionConflict
from strategy.parameters import StrategyApproval, normalize_symbol
from strategy.resolver import strategy_store

router = APIRouter(prefix='/strategy', tags=['Strategy'])


def get_store():
    return strategy_store()


def verify_strategy_token(request: Request, x_strategy_token: str | None = Header(default=None)):
    if getattr(request.state, 'web_owner', False):
        return
    expected = os.getenv('STRATEGY_ADMIN_TOKEN', '').strip()
    if len(expected) < 32:
        raise HTTPException(status_code=503, detail='Strategy approval is disabled: configure the admin token.')
    supplied = (x_strategy_token or '').encode('utf-8')
    if not secrets.compare_digest(supplied, expected.encode('utf-8')):
        raise HTTPException(status_code=401, detail='Invalid strategy approval token.')


def validated_key(symbol, timeframe):
    try:
        symbol = normalize_symbol(symbol)
        if timeframe not in TIMEFRAMES:
            raise ValueError('Unsupported timeframe.')
        return symbol, timeframe
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get('/params')
def get_params(symbol: str, timeframe: str, store=Depends(get_store)):
    symbol, timeframe = validated_key(symbol, timeframe)
    return {'params': store.get(symbol, timeframe)}


@router.get('/params/history')
def get_history(symbol: str, timeframe: str, store=Depends(get_store)):
    symbol, timeframe = validated_key(symbol, timeframe)
    return {'history': store.history(symbol, timeframe)}


@router.post('/params', dependencies=[Depends(verify_strategy_token)])
def approve_params(body: StrategyApproval, store=Depends(get_store)):
    try:
        record = store.save(body, body.expected_revision)
    except RevisionConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {'params': record, 'applies_to': 'new_evaluations_only'}
