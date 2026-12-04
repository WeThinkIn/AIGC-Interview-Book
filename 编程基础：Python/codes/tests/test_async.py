import asyncio
import contextvars
import unittest

from interview_python.pipeline import run_pipeline
from interview_python.registry import Registry, Tool
from interview_python.retries import RetryPolicy, TransientError, retry_async


async def numbers(count):
    for index in range(count):
        yield index


class PipelineTests(unittest.IsolatedAsyncioTestCase):
    async def test_exactly_once_and_concurrency(self):
        active, peak = 0, 0
        result = []

        async def transform(value):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            try:
                await asyncio.sleep(0)
                return value * 2
            finally:
                active -= 1

        async def sink(index, value):
            result.append((index, value))

        await run_pipeline(numbers(50), transform, sink, workers=3, capacity=2)
        self.assertEqual(sorted(result), [(i, i * 2) for i in range(50)])
        self.assertLessEqual(peak, 3)
        self.assertEqual(active, 0)

    async def test_slow_sink_backpressures_source(self):
        produced = 0
        reached = asyncio.Event()
        unblock = asyncio.Event()

        async def source():
            nonlocal produced
            for value in range(1000):
                produced += 1
                yield value

        async def identity(value):
            return value

        async def sink(index, value):
            reached.set()
            await unblock.wait()

        task = asyncio.create_task(
            run_pipeline(source(), identity, sink, workers=2, capacity=2)
        )
        try:
            await asyncio.wait_for(reached.wait(), 1)
            for _ in range(20):
                await asyncio.sleep(0)
            # 2 input + 2 output + 2 held by workers + 1 sink + 1 producer.
            self.assertLessEqual(produced, 8)
        finally:
            unblock.set()
            await task

    async def test_failure_cancels_siblings(self):
        active = 0

        async def transform(value):
            nonlocal active
            active += 1
            try:
                if value == 2:
                    raise ValueError("bad item")
                await asyncio.sleep(10)
                return value
            finally:
                active -= 1

        async def sink(index, value):
            return None

        with self.assertRaises(ExceptionGroup):
            async with asyncio.timeout(2):
                await run_pipeline(numbers(100), transform, sink, workers=3, capacity=1)
        self.assertEqual(active, 0)

    async def test_sink_failure_and_empty_source(self):
        async def identity(value):
            return value

        async def bad_sink(index, value):
            raise OSError("sink unavailable")

        await run_pipeline(numbers(0), identity, bad_sink, capacity=1)
        with self.assertRaises(ExceptionGroup):
            await run_pipeline(numbers(20), identity, bad_sink, capacity=1)

    async def test_outer_cancellation_cleans_up(self):
        started, stopped = asyncio.Event(), asyncio.Event()

        async def transform(value):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        async def sink(index, value):
            pass

        task = asyncio.create_task(
            run_pipeline(numbers(100), transform, sink, workers=1, capacity=1)
        )
        await asyncio.wait_for(started.wait(), 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(stopped.is_set())


class RetryTests(unittest.IsolatedAsyncioTestCase):
    async def test_retry_then_success(self):
        attempts = 0

        async def operation():
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise TransientError("busy")
            return 42

        result = await retry_async(operation, idempotent=True, policy=RetryPolicy(base_delay=0))
        self.assertEqual((result, attempts), (42, 3))

    async def test_permanent_failure_is_not_retried(self):
        calls = 0

        async def operation():
            nonlocal calls
            calls += 1
            raise PermissionError("invalid credential")

        with self.assertRaises(PermissionError):
            await retry_async(operation, idempotent=True)
        self.assertEqual(calls, 1)

    async def test_deadline_includes_waiting_for_permit(self):
        called = False

        async def operation():
            nonlocal called
            called = True

        with self.assertRaises(TimeoutError):
            await retry_async(
                operation,
                idempotent=True,
                limiter=asyncio.Semaphore(0),
                policy=RetryPolicy(total_timeout=0.01),
            )
        self.assertFalse(called)

    async def test_backoff_releases_permit(self):
        limiter = asyncio.Semaphore(1)
        failure = asyncio.Event()

        async def operation():
            failure.set()
            raise TransientError()

        task = asyncio.create_task(
            retry_async(
                operation,
                idempotent=True,
                limiter=limiter,
                policy=RetryPolicy(base_delay=1),
                random_fraction=lambda: 1,
            )
        )
        await failure.wait()
        try:
            async with asyncio.timeout(0.2):
                async with limiter:
                    pass
        finally:
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

    async def test_no_retry_permission(self):
        async def operation():
            raise AssertionError("must not call")

        with self.assertRaises(ValueError):
            await retry_async(operation, idempotent=False)

    async def test_bad_policy(self):
        for kwargs in (
            {"attempts": 0},
            {"total_timeout": 0},
            {"total_timeout": float("nan")},
            {"base_delay": -1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                RetryPolicy(**kwargs)


class RegistryAndContextTests(unittest.IsolatedAsyncioTestCase):
    async def test_registration_validation_and_freeze(self):
        async def echo(value):
            return value

        def parse(args):
            if set(args) != {"text"} or not isinstance(args["text"], str):
                raise ValueError("bad args")
            return args["text"]

        registry = Registry()
        registry.register("echo", Tool(parse, echo))
        with self.assertRaises(ValueError):
            registry.register("echo", Tool(parse, echo))
        registry.freeze()
        self.assertEqual(await registry.invoke("echo", {"text": "hello"}), "hello")
        with self.assertRaises(ValueError):
            await registry.invoke("echo", {"text": 1})
        with self.assertRaises(KeyError):
            await registry.invoke("absent", {})
        with self.assertRaises(RuntimeError):
            registry.register("new", Tool(parse, echo))

    async def test_request_context_isolation_and_reset(self):
        request_id = contextvars.ContextVar("request_id", default="none")

        async def request(value):
            token = request_id.set(value)
            try:
                await asyncio.sleep(0)
                return await asyncio.to_thread(request_id.get)
            finally:
                request_id.reset(token)

        self.assertEqual(await asyncio.gather(request("a"), request("b")), ["a", "b"])
        self.assertEqual(request_id.get(), "none")


if __name__ == "__main__":
    unittest.main()
