"""Mainnet read transport: only time, key permissions and Spot balance GETs."""
import asyncio
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import hmac
import ipaddress
import re
import socket
import time
from urllib.parse import urlencode

import aiohttp

ROOT = 'https://api.binance.com'
ALLOWED = frozenset({'/api/v3/time', '/sapi/v1/account/apiRestrictions', '/api/v3/account'})
REQUIRED_OFF = ('enableWithdrawals', 'enableSpotAndMarginTrading', 'enableInternalTransfer',
                'enableMargin', 'enableFutures', 'permitsUniversalTransfer')


class AccountReadError(Exception):
    def __init__(self, message, status=502):
        super().__init__(message)
        self.status = status


def now():
    return datetime.now(timezone.utc).isoformat()


def check_permissions(data):
    if not isinstance(data, dict) or data.get('enableReading') is not True:
        raise AccountReadError('Binance لم يؤكد صلاحية Enable Reading لهذا المفتاح.', 409)
    if data.get('ipRestrict') is not True:
        raise AccountReadError('فعّل Restrict access to trusted IPs only وأضف عنوان الخادم قبل الربط.', 409)
    missing = [key for key in REQUIRED_OFF if type(data.get(key)) is not bool]
    enabled = [key for key, value in data.items() if value is True and
        key.startswith(('enable', 'permits')) and key not in ('enableReading', 'enableFixReadOnly')]
    if enabled:
        raise AccountReadError('المفتاح ليس للقراءة فقط. عطّل هذه الصلاحيات في Binance: ' + ', '.join(enabled), 409)
    if missing:
        raise AccountReadError('تعذر تأكيد صلاحيات القراءة فقط؛ لم تُرجع Binance هذه الحقول: ' + ', '.join(missing), 409)
    return dict(read_only=True, ip_restricted=True, checked_at=now())


def parse_balances(data):
    if not isinstance(data, dict) or not isinstance(data.get('balances'), list) or data.get('accountType') != 'SPOT':
        raise AccountReadError('لم تُرجع Binance كشف Spot صالحًا؛ لم نفترض رصيدًا صفريًا.')
    balances = []
    seen = set()
    try:
        for item in data['balances']:
            asset = item['asset']
            if not isinstance(asset, str) or not re.fullmatch(r'[A-Z0-9]{1,25}', asset) or asset in seen:
                raise ValueError()
            seen.add(asset)
            free, locked = Decimal(str(item['free'])), Decimal(str(item['locked']))
            if not free.is_finite() or not locked.is_finite() or min(free, locked) < 0:
                raise ValueError()
            if free or locked or asset == 'USDT':
                balances.append(dict(asset=asset, free=str(free), locked=str(locked), total=str(free + locked)))
    except (KeyError, TypeError, ValueError, InvalidOperation):
        raise AccountReadError('وصلت بيانات رصيد غير صالحة؛ لم تُعرض أرقام تقديرية.') from None
    if 'USDT' not in seen:
        balances.append(dict(asset='USDT', free='0', locked='0', total='0'))
    balances.sort(key=lambda row: (row['asset'] != 'USDT', row['asset']))
    return dict(mode='mainnet_read_only', wallet='SPOT', balances=balances, fetched_at=now())


class BinanceReadClient:
    def __init__(self, api_key, secret):
        self.api_key, self.secret = api_key, secret

    async def get(self, path, *, timestamp=None):
        if path not in ALLOWED:
            raise AccountReadError('هذا المسار غير مسموح في عميل القراءة فقط.', 403)
        params, headers = {}, {}
        if path != '/api/v3/time':
            if timestamp is None:
                raise AccountReadError('وقت توقيع الطلب غير متاح.')
            params = {'timestamp': timestamp, 'recvWindow': 5 * 1e3}
            params['recvWindow'] = int(params['recvWindow'])
            if path == '/api/v3/account':
                params['omitZeroBalances'] = 'true'
            params['signature'] = hmac.new(self.secret.encode(), urlencode(params).encode(), hashlib.sha256).hexdigest()
            headers['X-MBX-APIKEY'] = self.api_key
        try:
            connector = aiohttp.TCPConnector(family=socket.AF_INET)
            async with aiohttp.ClientSession(connector=connector, timeout=aiohttp.ClientTimeout(total=15)) as session:
                async with session.get(ROOT + path, params=params, headers=headers, allow_redirects=False) as response:
                    try:
                        data = await response.json()
                    except (ValueError, aiohttp.ClientError):
                        raise AccountReadError('استجابة Binance غير قابلة للقراءة.') from None
                    if response.status != 2 * 10 * 10:
                        code = data.get('code') if isinstance(data, dict) else None
                        code = code if type(code) is int else None
                        messages = {
                            -2015: 'Binance رفض المفتاح أو عنوان IP أو الصلاحيات. تحقق من مفتاح الحساب الأساسي وقائمة IP.',
                            -2014: 'صيغة مفتاح Binance غير صحيحة.',
                            -1022: 'توقيع Binance غير صالح؛ تحقق من الـSecret الخاص بهذا المفتاح.',
                            -1021: 'رفض Binance توقيت الطلب؛ أعد المحاولة بعد التحقق من ساعة الخادم.',
                        }
                        message = messages.get(code, 'رفض Binance طلب القراءة. تحقق من الحساب وصلاحيات المفتاح والمنطقة.')
                        if response.status == 451:
                            message = 'خدمة Binance غير متاحة من منطقة استضافة الخادم. لم نحاول تجاوز القيد.'
                        if response.status in (418, 429):
                            message = 'قيدت Binance معدل طلبات القراءة؛ انتظر قبل التحديث.'
                        raise AccountReadError(message + f' [HTTP {response.status}, code {code}]')
                    return data
        except (asyncio.TimeoutError, aiohttp.ClientError):
            raise AccountReadError('تعذر اتصال الخادم بـBinance أو انتهت المهلة. لم يُنفذ أي طلب تداول.') from None

    async def permissions_and_balance(self):
        clock = await self.get('/api/v3/time')
        server_time = clock.get('serverTime') if isinstance(clock, dict) else None
        if not isinstance(server_time, int) or server_time <= 0:
            raise AccountReadError('تعذر الحصول على وقت Binance لتوقيع طلب القراءة.')
        started = time.monotonic()
        permissions = check_permissions(await self.get('/sapi/v1/account/apiRestrictions', timestamp=server_time))
        current = server_time + int((time.monotonic() - started) * 1e3)
        balances = parse_balances(await self.get('/api/v3/account', timestamp=current))
        balances['permissions'] = permissions
        return balances


async def server_ipv4():
    async def observe(url, json_response):
        connector = aiohttp.TCPConnector(family=socket.AF_INET)
        async with aiohttp.ClientSession(connector=connector, timeout=aiohttp.ClientTimeout(total=10)) as session:
            async with session.get(url, allow_redirects=False) as response:
                if response.status != 2 * 10 * 10:
                    raise ValueError()
                value = (await response.json())['ip'] if json_response else (await response.text()).strip()
                address = ipaddress.IPv4Address(value)
                if not address.is_global:
                    raise ValueError()
                return str(address)
    try:
        addresses = await asyncio.gather(observe('https://api.ipify.org?format=json', True),
            observe('https://checkip.amazonaws.com', False))
        if len(set(addresses)) != 1:
            raise ValueError()
        return dict(ip=addresses[0], verified=True, observed_by=['ipify', 'AWS CheckIP'], verified_at=now())
    except (ValueError, KeyError, TypeError, asyncio.TimeoutError, aiohttp.ClientError):
        raise AccountReadError('تعذر تأكيد عنوان خروج الخادم من المصدرين؛ لا نعرض IP مفترضًا.') from None
