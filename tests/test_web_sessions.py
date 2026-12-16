import json
import os
import tempfile
import time
import unittest
from unittest.mock import patch
from fastapi import FastAPI, Request
from api.authentication import ApiAuthentication
from api.web_sessions import COOKIE, LIFETIME, IDLE, WebSessions, router

ORIGIN = 'https://owner.example'
PASSWORD = 'test-only-password-1234'


async def call(app, path, body=None, cookie='', csrf='', origin=ORIGIN, method=None):
    payload = json.dumps(body).encode() if body is not None else b''
    headers = [(b'content-type', b'application/json'), (b'origin', origin.encode()),
               (b'cookie', cookie.encode()), (b'x-csrf-token', csrf.encode())]
    scope = dict(type='http', asgi={'version': '3.0'}, http_version='1.1',
                 method=method or ('POST' if body is not None else 'GET'), scheme='https',
                 path=path, raw_path=path.encode(), query_string=b'', headers=headers,
                 server=('owner.example', 443), client=('127.0.0.1', 123), root_path='')
    messages = []
    async def receive():
        return {'type': 'http.request', 'body': payload, 'more_body': False}
    async def send(message):
        messages.append(message)
    await app(scope, receive, send)
    start = next(m for m in messages if m['type'] == 'http.response.start')
    result = json.loads(b''.join(m.get('body', b'') for m in messages if m['type'] == 'http.response.body'))
    cookies = [v.decode() for k, v in start.get('headers', []) if k == b'set-cookie']
    return start['status'], result, cookies


class WebSessionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        env = patch.dict(os.environ, {'QUANT_WEB_AUTH_DB': self.tmp.name+'/auth.sqlite3',
            'QUANT_WEB_ORIGIN': ORIGIN, 'QUANT_API_TOKEN': 'native-token-'*4})
        env.start(); self.addCleanup(env.stop)
        self.store = WebSessions()
        self.bootstrap = self.store.bootstrap()
        self.app = FastAPI()
        self.app.include_router(router)
        self.app.add_middleware(ApiAuthentication)
        self.effects = []
        @self.app.api_route('/private', methods=['GET', 'POST'])
        def private(request: Request):
            self.effects.append('read')
            return {'owner': request.state.web_owner}

    async def setup_owner(self):
        result = await call(self.app, '/web-auth/setup', {'username': 'shami',
            'password': PASSWORD, 'setup_token': self.bootstrap})
        self.assertEqual(result[0], 200, result[1])
        return result[2][0].split(';')[0], result[1]['csrf']

    async def test_one_use_setup_hashes_password_and_never_returns_api_credentials(self):
        cookie, csrf = await self.setup_owner()
        self.assertIn(COOKIE, cookie)
        with self.store.db() as db:
            owner = dict(db.execute('SELECT * FROM owner').fetchone())
            session = dict(db.execute('SELECT * FROM sessions').fetchone())
            self.assertIsNone(db.execute('SELECT * FROM setup').fetchone())
        self.assertNotIn(PASSWORD, str(owner))
        self.assertNotIn(cookie.split('=', 1)[1], str(session))
        status, data, _ = await call(self.app, '/web-auth/status', cookie=cookie)
        self.assertTrue(data['authenticated']); self.assertEqual(data['csrf'], csrf)
        self.assertEqual(set(data), {'configured', 'authenticated', 'username', 'csrf'})
        status, _, _ = await call(self.app, '/web-auth/setup', {'username':'shami',
            'password': PASSWORD, 'setup_token':self.bootstrap})
        self.assertEqual(status, 403)

    async def test_forged_setup_and_cross_origin_rejected(self):
        body = {'username':'shami', 'password':PASSWORD, 'setup_token':'forged'}
        self.assertEqual((await call(self.app, '/web-auth/setup', body))[0], 403)
        body['setup_token'] = self.bootstrap
        self.assertEqual((await call(self.app, '/web-auth/setup', body, origin='https://evil.example'))[0], 403)
        self.assertFalse(self.store.configured())

    async def test_login_csrf_logout_and_cookie_flags(self):
        cookie, csrf = await self.setup_owner()
        self.assertEqual((await call(self.app, '/private', cookie=cookie))[0], 200)
        self.assertEqual((await call(self.app, '/private', {}, cookie=cookie))[0], 403)
        self.assertEqual((await call(self.app, '/private', {}, cookie=cookie, csrf=csrf,
                                     origin='https://evil.example'))[0], 403)
        self.assertEqual((await call(self.app, '/private', {}, cookie=cookie, csrf=csrf))[0], 200)
        self.assertEqual((await call(self.app, '/web-auth/logout', {}, cookie=cookie))[0], 403)
        self.assertEqual((await call(self.app, '/web-auth/logout', {}, cookie=cookie, csrf=csrf))[0], 200)
        self.assertEqual((await call(self.app, '/private', cookie=cookie))[0], 401)
        status, data, cookies = await call(self.app, '/web-auth/login', {'username':'shami','password':PASSWORD})
        self.assertEqual(status, 200)
        for flag in ['HttpOnly', 'Secure', 'SameSite=strict', 'Path=/']:
            self.assertIn(flag, cookies[0])
        self.assertNotIn('Domain=', cookies[0])
        self.assertNotIn(PASSWORD, json.dumps(data))

    async def test_bad_password_throttled_and_no_password_echo(self):
        await self.setup_owner()
        for _ in range(9):
            status, data, _ = await call(self.app, '/web-auth/login', {'username':'shami','password':'wrong-secret'})
            self.assertEqual(status, 401)
            self.assertNotIn('wrong-secret', str(data))
        self.assertEqual((await call(self.app, '/web-auth/login', {'username':'shami','password':PASSWORD}))[0], 429)

    async def test_idle_and_absolute_expiry(self):
        for column, age in [('seen', IDLE), ('created', LIFETIME)]:
            token, _ = self.store.create()
            with self.store.db() as db:
                db.execute(f'UPDATE sessions SET {column}=?', (time.time()-age-1,))
            self.assertIsNone(self.store.session(COOKIE+'='+token))

    async def test_dedicated_guards_accept_only_trusted_middleware_state(self):
        from api.binance_account_routes import verify_account_token
        from api.strategy_routes import verify_strategy_token
        from types import SimpleNamespace
        from fastapi import HTTPException
        for guard in [verify_account_token, verify_strategy_token]:
            guard(SimpleNamespace(state=SimpleNamespace(web_owner=True)), None)
            with self.assertRaises(HTTPException):
                guard(SimpleNamespace(state=SimpleNamespace()), 'invalid')
