from pathlib import Path
import hashlib
import json
import os
import tempfile
import time
from contextlib import contextmanager

def fingerprint(path):
    path = Path(path)
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def atomic_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=path.name, dir=path.parent)
    try:
        with os.fdopen(handle, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def dump_artifact(artifact, path):
    import joblib
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=path.name, dir=path.parent)
    os.close(handle)
    try:
        joblib.dump(artifact, temporary)
        with open(temporary, 'rb') as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@contextmanager
def exclusive_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as stream:
        stream.seek(0)
        if os.name == 'nt':
            import msvcrt
            if not path.stat().st_size:
                stream.write(b'x')
                stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            if os.name == 'nt':
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)

class Store:
    def __init__(self, root):
        self.root = Path(root)
        self.path = self.root / 'state/auto_training.json'

    def save(self, state):
        atomic_bytes(self.path, json.dumps(state, allow_nan=False, indent=2).encode())

    def read(self):
        return json.loads(self.path.read_text(encoding='utf-8')) if self.path.exists() else {}

    def finish(self, timeframe, pending, result):
        if not result.get('accepted'):
            return False
        if timeframe not in ('1m', '5m', '15m', '1h', '4h', '1d'):
            raise ValueError('Unsupported timeframe')
        directory = (self.root / pending['directory']).resolve()
        if not directory.is_relative_to((self.root / 'models/auto_candidates').resolve()):
            raise ValueError('Invalid candidate directory')
        candidate = directory / 'candidate.joblib'
        active = self.root / 'models' / f'spot_lgbm_{timeframe}.joblib'
        with exclusive_lock(self.root / 'state/training.lock'):
            if fingerprint(active) != pending['incumbent_hash']:
                raise ValueError('Incumbent changed; candidate superseded')
            if fingerprint(candidate) != pending['candidate_hash']:
                raise ValueError('Candidate changed; promotion refused')
            atomic_bytes(active, candidate.read_bytes())
        return True

    def rollback(self, timeframe):
        state = self.read()
        pending = state['frames'][timeframe].get('rollback')
        if not pending or not pending.get('incumbent_hash'):
            raise ValueError('No rollback model available')
        directory = (self.root / pending['directory']).resolve()
        if not directory.is_relative_to((self.root / 'models/auto_candidates').resolve()):
            raise ValueError('Invalid rollback directory')
        active = self.root / 'models' / f'spot_lgbm_{timeframe}.joblib'
        previous = directory / 'incumbent.joblib'
        with exclusive_lock(self.root / 'state/training.lock'):
            if fingerprint(active) != pending['candidate_hash'] or fingerprint(previous) != pending['incumbent_hash']:
                raise ValueError('Model changed; rollback refused')
            atomic_bytes(active, previous.read_bytes())
            state['frames'][timeframe].update(phase='rolled_back', rollback=None, pending=None,
                                               current_reason_codes=['rolled_back'],
                                               last_transition_at=time.time())
            self.save(state)

    def prune(self, state):
        import re
        import shutil
        base = self.root / 'models/auto_candidates'
        protected = {str((self.root / item['directory']).resolve())
                     for frame in state['frames'].values()
                     for item in (frame.get('pending'), frame.get('rollback')) if item and item.get('directory')}
        for tf in ('1m', '5m', '15m', '1h', '4h', '1d'):
            runs = sorted((p for p in base.glob(f'{tf}-*') if p.is_dir() and not p.is_symlink()
                           and re.fullmatch(tf + r'-[a-f0-9]{32}', p.name)),
                          key=lambda p: p.stat().st_mtime, reverse=True)
            for path in runs[2:]:
                if str(path.resolve()) not in protected and path.resolve().parent == base.resolve():
                    shutil.rmtree(path)
