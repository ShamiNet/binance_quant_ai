import asyncio
import json
from pathlib import Path
import re

from fastapi import APIRouter, Depends, Header, HTTPException, Request

from account.binance_readonly import BinanceReadClient, AccountReadError, server_ipv4, now
from storage.binance_read_credentials import BinanceReadStore

store = BinanceReadStore(Path(__file__).resolve().parents[1] / 'state')
lock = asyncio.Lock()


def verify_account_token(request: Request, x_binance_account_token: str | None = Header(default=None)):
    if getattr(request.state, 'web_owner', False):
        return
    if not store.admin_matches(x_binance_account_token):
        raise HTTPException(status_code=401, detail='رمز إدارة ربط الحساب الأساسي غير صحيح أو غير محمّل.')


router = APIRouter(prefix='/binance-account', tags=['Binance main account: read only'],
    dependencies=[Depends(verify_account_token)])


@router.get('/status')
async def status():
    try:
        return store.public()
    except ValueError as error:
        raise HTTPException(status_code=503, detail=str(error)) from None


@router.get('/server-ip')
async def ip_status():
    try:
        return await server_ipv4()
    except AccountReadError as error:
        raise HTTPException(status_code=error.status, detail=str(error)) from None


@router.post('/connect')
async def connect(request: Request):
    try:
        raw = await request.body()
        if len(raw) > 4096:
            raise ValueError()
        data = json.loads(raw)
        if not isinstance(data, dict) or set(data) - {'api_key', 'api_secret', 'label'}:
            raise ValueError()
        for field in ('api_key', 'api_secret'):
            if not isinstance(data.get(field), str) or not re.fullmatch(r'[A-Za-z0-9_\-]{32,256}', data[field]):
                raise ValueError()
        label = data.get('label', 'حساب Binance الأساسي')
        if not isinstance(label, str) or not label.strip() or len(label) > 60:
            raise ValueError()
    except (ValueError, TypeError):
        raise HTTPException(status_code=422, detail='أدخل مفتاح HMAC وSecret صحيحين واسم حساب صالح. لا تُرسل مفاتيح Testnet.') from None
    if lock.locked():
        raise HTTPException(status_code=429, detail='انتظر انتهاء فحص القراءة الحالي.')
    async with lock:
        try:
            ip = await server_ipv4()
            result = await BinanceReadClient(data['api_key'], data['api_secret']).permissions_and_balance()
            store.save(dict(api_key=data['api_key'], api_secret=data['api_secret'], label=label.strip(), verified_at=now()))
            return dict(**result, configured=True, label=label.strip(), server_ip=ip)
        except AccountReadError as error:
            raise HTTPException(status_code=error.status, detail=str(error)) from None
        except (OSError, ValueError):
            raise HTTPException(status_code=503, detail='اكتمل طلب القراءة أو فحصه، لكن تعذر حفظ الربط المشفر؛ لم تُستبدل المفاتيح السابقة.') from None


@router.get('/balance')
async def balance():
    if lock.locked():
        raise HTTPException(status_code=429, detail='انتظر انتهاء فحص القراءة الحالي.')
    async with lock:
        try:
            data = store.read()
            if data is None:
                raise HTTPException(status_code=409, detail='أضف مفاتيح الحساب الأساسي للقراءة أولًا.')
            return await BinanceReadClient(data['api_key'], data['api_secret']).permissions_and_balance()
        except AccountReadError as error:
            raise HTTPException(status_code=error.status, detail=str(error)) from None
        except (ValueError, OSError):
            raise HTTPException(status_code=503, detail='تعذر قراءة الربط المشفر المحفوظ.') from None


@router.post('/disconnect')
async def disconnect():
    if lock.locked():
        raise HTTPException(status_code=429, detail='انتظر انتهاء فحص القراءة الحالي.')
    async with lock:
        store.remove()
    return {'configured': False, 'mode': 'mainnet_read_only'}
