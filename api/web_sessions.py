"""Owner-only browser sessions. No API credentials leave the server."""
import asyncio
from contextlib import contextmanager
import hashlib
import hmac
from http.cookies import SimpleCookie, CookieError
import os
from pathlib import Path
import secrets
import sqlite3
import time

from fastapi import APIRouter, HTTPException, Request
from starlette.responses import JSONResponse

COOKIE = '__Host-quant_session'
LIFETIME = 12 * 3600
IDLE = 2 * 3600
PUBLIC_PATHS = {'/web-auth/status', '/web-auth/login', '/web-auth/setup', '/web-auth/logout'}
router = APIRouter(prefix='/web-auth', tags=['Web login'])


def origin():
    return os.getenv('QUANT_WEB_ORIGIN', 'https://irtiqaa.freemyip.com').rstrip('/')


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def password_hash(password, salt):
    return hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=16384,
                          r=8, p=1, dklen=32).hex()


class WebSessions:
    def __init__(self):
        self.path = Path(os.getenv('QUANT_WEB_AUTH_DB', str(
            Path(__file__).resolve().parents[1] / 'state' / 'web_auth.sqlite3')))

    @contextmanager
    def db(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=10)
        os.chmod(self.path, 0o600)
        db.row_factory = sqlite3.Row
        db.executescript('''
        CREATE TABLE IF NOT EXISTS owner (id INTEGER PRIMARY KEY CHECK(id=1), username TEXT, salt TEXT, hash TEXT);
        CREATE TABLE IF NOT EXISTS setup (id INTEGER PRIMARY KEY CHECK(id=1), hash TEXT, expires REAL);
        CREATE TABLE IF NOT EXISTS sessions (hash TEXT PRIMARY KEY, csrf TEXT, created REAL, seen REAL);
        CREATE TABLE IF NOT EXISTS attempts (ip TEXT, at REAL);
        ''')
        try:
            with db:
                yield db
        finally:
            db.close()

    def configured(self):
        with self.db() as db:
            return db.execute('SELECT 1 FROM owner').fetchone() is not None

    def bootstrap(self):
        """Operator-only: issue an expiring one-use setup link, never a password."""
        token = secrets.token_urlsafe(32)
        with self.db() as db:
            db.execute('BEGIN IMMEDIATE')
            if db.execute('SELECT 1 FROM owner').fetchone():
                raise ValueError('Web account is already configured.')
            db.execute('INSERT OR REPLACE INTO setup VALUES (1,?,?)',
                       (digest(token), time.time() + 1800))
        return token

    def throttle(self, ip):
        now = time.time()
        with self.db() as db:
            db.execute('BEGIN IMMEDIATE')
            db.execute('DELETE FROM attempts WHERE at < ?', (now - 600,))
            count = db.execute('SELECT count(*) FROM attempts WHERE ip=?', (ip,)).fetchone()[0]
            total = db.execute('SELECT count(*) FROM attempts WHERE at>?', (now - 60,)).fetchone()[0]
            if count >= 10 or total >= 60:
                raise HTTPException(429, 'محاولات كثيرة؛ انتظر عشر دقائق ثم حاول مجددًا.')
            db.execute('INSERT INTO attempts VALUES (?,?)', (ip, now))

    def setup(self, username, password, token):
        salt = secrets.token_hex(16)
        hashed = password_hash(password, salt)
        with self.db() as db:
            db.execute('BEGIN IMMEDIATE')
            setup = db.execute('SELECT * FROM setup').fetchone()
            if (db.execute('SELECT 1 FROM owner').fetchone() or not setup
                    or setup['expires'] < time.time()
                    or not hmac.compare_digest(setup['hash'], digest(token))):
                raise HTTPException(403, 'رابط التهيئة غير صالح أو انتهت صلاحيته.')
            db.execute('INSERT INTO owner VALUES (1,?,?,?)', (username, salt, hashed))
            db.execute('DELETE FROM setup')

    def login(self, username, password):
        with self.db() as db:
            row = db.execute('SELECT * FROM owner').fetchone()
        salt = row['salt'] if row else '00' * 16
        supplied = password_hash(password, salt)
        valid = hmac.compare_digest(supplied, row['hash'] if row else '00' * 32)
        if not (row and valid and hmac.compare_digest(username.encode(), row['username'].encode())):
            raise HTTPException(401, 'اسم المستخدم أو كلمة المرور غير صحيحة.')

    def create(self):
        token, csrf = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
        now = time.time()
        with self.db() as db:
            db.execute('DELETE FROM sessions WHERE created<? OR seen<?', (now-LIFETIME, now-IDLE))
            db.execute('INSERT INTO sessions VALUES (?,?,?,?)', (digest(token), csrf, now, now))
        return token, csrf

    def session(self, cookie_header):
        cookies = SimpleCookie()
        try:
            cookies.load(cookie_header)
            token = cookies[COOKIE].value
        except (KeyError, ValueError, CookieError):
            return None
        if len(token) > 128:
            return None
        key, now = digest(token), time.time()
        with self.db() as db:
            row = db.execute('SELECT * FROM sessions WHERE hash=?', (key,)).fetchone()
            if not row or row['created'] < now-LIFETIME or row['seen'] < now-IDLE:
                db.execute('DELETE FROM sessions WHERE hash=?', (key,))
                return None
            db.execute('UPDATE sessions SET seen=? WHERE hash=?', (now, key))
            return dict(row)

    def revoke(self, key):
        with self.db() as db:
            db.execute('DELETE FROM sessions WHERE hash=?', (key,))


def require_origin(request):
    if request.headers.get('origin') != origin():
        raise HTTPException(403, 'مصدر طلب تسجيل الدخول غير مسموح.')


def session_allowed(session, method, headers):
    if headers.get(b'sec-fetch-site') == b'cross-site':
        return False
    if method in {'GET', 'HEAD', 'OPTIONS'}:
        return True
    return (headers.get(b'origin', b'').decode() == origin()
            and hmac.compare_digest(headers.get(b'x-csrf-token', b''), session['csrf'].encode()))


async def credentials(request):
    require_origin(request)
    if request.headers.get('content-type', '').split(';')[0] != 'application/json':
        raise HTTPException(400, 'صيغة الطلب غير صالحة.')
    WebSessions().throttle(request.client.host if request.client else 'unknown')
    raw = await request.body()
    if len(raw) > 4096:
        raise HTTPException(400, 'صيغة الطلب غير صالحة.')
    try:
        import json
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError()
        username, password = data.get('username'), data.get('password')
        if (not isinstance(username, str) or not isinstance(password, str)
                or len(username) > 64 or not 1 <= len(password) <= 128):
            raise ValueError()
        return data
    except (ValueError, TypeError):
        raise HTTPException(400, 'بيانات تسجيل الدخول غير صالحة.') from None


def logged_in(store):
    token, csrf = store.create()
    response = JSONResponse({'authenticated': True, 'username': 'shami', 'csrf': csrf},
                            headers={'Cache-Control': 'no-store'})
    response.set_cookie(COOKIE, token, max_age=LIFETIME, secure=True,
                        httponly=True, samesite='strict', path='/')
    return response


@router.get('/status')
def status(request: Request):
    store = WebSessions()
    session = store.session(request.headers.get('cookie', ''))
    if session and not session_allowed(session, 'GET', dict(request.scope['headers'])):
        session = None
    return JSONResponse({'configured': store.configured(), 'authenticated': bool(session),
                         'username': 'shami', 'csrf': session['csrf'] if session else None},
                        headers={'Cache-Control': 'no-store'})


@router.post('/setup')
async def setup(request: Request):
    data = await credentials(request)
    token = data.get('setup_token')
    if data['username'] != 'shami' or len(data['password']) < 12 or not isinstance(token, str) or len(token) > 128:
        raise HTTPException(400, 'استخدم الاسم shami وكلمة مرور من 12 حرفًا على الأقل ورابط التهيئة.')
    store = WebSessions()
    await asyncio.to_thread(store.setup, data['username'], data['password'], token)
    return logged_in(store)


@router.post('/login')
async def login(request: Request):
    data = await credentials(request)
    store = WebSessions()
    await asyncio.to_thread(store.login, data['username'], data['password'])
    # Rotate any existing browser session on login.
    previous = store.session(request.headers.get('cookie', ''))
    if previous:
        store.revoke(previous['hash'])
    return logged_in(store)


@router.post('/logout')
def logout(request: Request):
    require_origin(request)
    store = WebSessions()
    session = store.session(request.headers.get('cookie', ''))
    if session:
        if not session_allowed(session, 'POST', dict(request.scope['headers'])):
            raise HTTPException(403, 'جلسة غير صالحة؛ حدّث الصفحة.')
        store.revoke(session['hash'])
    response = JSONResponse({'authenticated': False}, headers={'Cache-Control': 'no-store'})
    response.delete_cookie(COOKIE, path='/', secure=True, httponly=True, samesite='strict')
    return response
