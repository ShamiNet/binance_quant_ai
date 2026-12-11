"""One CPU-bound trainer at a time across HTTP and scheduled processes."""
from functools import wraps
from ai.auto_store import exclusive_lock
from config.settings import settings


def serialized_training(function):
    @wraps(function)
    def run(*args, **kwargs):
        with exclusive_lock(settings.base_dir / 'state/training.lock'):
            return function(*args, **kwargs)
    return run
