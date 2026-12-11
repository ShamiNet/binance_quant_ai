import asyncio
import threading
import unittest
from backtest.worker import run_cpu


class WorkerTests(unittest.IsolatedAsyncioTestCase):
    async def test_event_loop_progresses_while_simulation_is_waiting(self):
        started, release = threading.Event(), threading.Event()

        def simulation():
            started.set()
            release.wait(timeout=2.)
            return 7

        job = asyncio.create_task(run_cpu(simulation))
        try:
            self.assertTrue(await asyncio.to_thread(started.wait, 1.))
            await asyncio.sleep(0.01)
            self.assertFalse(job.done())
        finally:
            release.set()
        self.assertEqual(await job, 7)

    async def test_worker_exception_is_propagated(self):
        def simulation():
            raise ValueError('invalid-history')

        with self.assertRaisesRegex(ValueError, 'invalid-history'):
            await run_cpu(simulation)

    async def test_only_two_simulations_run_concurrently(self):
        release, started = threading.Event(), threading.Event()
        lock = threading.Lock()
        running, maximum = 0, 0

        def simulation():
            nonlocal running, maximum
            with lock:
                running += 1
                maximum = max(maximum, running)
                if running == 2:
                    started.set()
            release.wait(timeout=2.)
            with lock:
                running -= 1

        jobs = [asyncio.create_task(run_cpu(simulation)) for _ in range(4)]
        try:
            self.assertTrue(await asyncio.to_thread(started.wait, 1.))
            await asyncio.sleep(0.02)
            self.assertEqual(maximum, 2)
        finally:
            release.set()
            await asyncio.gather(*jobs)
