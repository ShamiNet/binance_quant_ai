"""Encrypted main-account read credentials; never imported by trade executors."""
import json
import os
from pathlib import Path
import secrets
import stat
import tempfile

from cryptography.fernet import Fernet, InvalidToken

PRIVATE_MODE = stat.S_IRUSR | stat.S_IWUSR


def private_create(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, PRIVATE_MODE)
    except FileExistsError:
        return
    with os.fdopen(handle, 'wb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


class BinanceReadStore:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.cipher = self.folder / 'binance_read_account.enc'
        self.master = self.folder / 'binance_read_master.key'
        self.admin = self.folder / 'binance_read_admin.token'

    def ensure_admin(self):
        private_create(self.admin, secrets.token_urlsafe(48).encode())
        token = self.admin.read_text().strip()
        if len(token) < 32 or any(char.isspace() for char in token):
            raise ValueError('رمز إدارة الربط غير صالح على الخادم.')
        return token

    def admin_matches(self, supplied):
        if not self.admin.exists():
            return False
        expected = self.admin.read_text().strip()
        return len(expected) >= 32 and secrets.compare_digest(expected.encode(), (supplied or '').encode())

    def read(self):
        if not self.cipher.exists():
            return None
        if not self.master.exists():
            raise ValueError('مفتاح فك تشفير ربط Binance غير متاح؛ لا تستبدل الملفات المحفوظة.')
        try:
            return json.loads(Fernet(self.master.read_bytes()).decrypt(self.cipher.read_bytes()))
        except (InvalidToken, ValueError, TypeError):
            raise ValueError('تعذر فك تشفير ربط Binance المحفوظ.') from None

    def save(self, data):
        if self.cipher.exists() and not self.master.exists():
            raise ValueError('مفتاح التشفير المحفوظ مفقود؛ لم يُستبدل الربط.')
        private_create(self.master, Fernet.generate_key())
        encrypted = Fernet(self.master.read_bytes()).encrypt(json.dumps(data).encode())
        handle, temporary = tempfile.mkstemp(prefix='.binance-read-', dir=self.folder)
        try:
            os.chmod(temporary, PRIVATE_MODE)
            with os.fdopen(handle, 'wb') as stream:
                stream.write(encrypted)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.cipher)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def public(self):
        data = self.read()
        return dict(configured=data is not None, mode='mainnet_read_only',
            label=data.get('label') if data else None,
            verified_at=data.get('verified_at') if data else None)

    def remove(self):
        self.cipher.unlink(missing_ok=True)
