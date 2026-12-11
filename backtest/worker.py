"""Bound CPU-heavy simulations independently of the position-guard event loop."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from threading import BoundedSemaphore

_workers = ThreadPoolExecutor(max_workers=2, thread_name_prefix='quant-backtest')
_slots = BoundedSemaphore(4)


class WorkerBusy(RuntimeError):
    pass


async def run_cpu(function, **kwargs):
    if not _slots.acquire(blocking=False):
        raise WorkerBusy('Backtest capacity is busy; retry later.')
    try:
        future = _workers.submit(partial(function, **kwargs))
    except BaseException:
        _slots.release()
        raise
    future.add_done_callback(lambda _: _slots.release())
    return await asyncio.wrap_future(future)
