import asyncio
import contextvars
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from importlib import reload

import diskcache
import pytest
from diskcache import Cache, UNKNOWN
from outlines.caching import CloudpickleDisk


@pytest.fixture
def temp_dir():
    """Create a temporary directory for testing."""
    directory = tempfile.mkdtemp()
    yield directory


@pytest.fixture
def refresh_environment():
    """Refresh the test environment.

    This deletes any reference to `outlines` in the modules dictionary and unsets the
    `OUTLINES_CACHE_DIR` environment variable if set. This is necessary because we
    are using a module variable to hold the cache.

    """
    import sys

    for key in list(sys.modules.keys()):
        if "outlines" in key:
            del sys.modules[key]

    try:
        del os.environ["OUTLINES_CACHE_DIR"]
    except KeyError:
        pass


@pytest.fixture
def test_cache(refresh_environment):
    """Initialize a temporary cache and delete it after the test has run."""
    with tempfile.TemporaryDirectory() as tempdir:
        os.environ["OUTLINES_CACHE_DIR"] = tempdir
        import outlines

        memory = outlines.get_cache()
        assert memory.directory == tempdir

        yield outlines.caching.cache()

        memory.clear()


def test_get_cache(test_cache):
    import outlines

    memory = outlines.get_cache()
    assert isinstance(memory, diskcache.Cache)

    # If the cache is enabled then the size
    # of `store` should not increase the
    # second time `f` is called.
    store = list()

    @test_cache
    def f(x):
        store.append(1)
        return x

    f(1)
    store_size = len(store)

    f(1)
    assert len(store) == store_size

    f(2)
    assert len(store) == store_size + 1


def test_disable_cache(test_cache):
    """Make sure that we can disable the cache."""
    import outlines

    outlines.disable_cache()

    # If the cache is disabled then the size
    # of `store` should increase every time
    # `f` is called.
    store = list()

    @test_cache
    def f(x):
        store.append(1)
        return x

    f(1)
    store_size = len(store)
    f(1)
    assert len(store) == store_size + 1


def test_clear_cache(test_cache):
    """Make sure that we can clear the cache."""
    import outlines

    store = list()

    @test_cache
    def f(x):
        store.append(1)
        return x

    # The size of `store` does not increase since
    # `f` is cached after the first run.
    f(1)
    store_size = len(store)
    f(1)
    assert len(store) == store_size

    # The size of `store` should increase if we call `f`
    # after clearing the cache.
    outlines.clear_cache()
    f(1)
    assert len(store) == store_size + 1


def test_version_upgrade_cache_invalidate(test_cache, mocker):
    """Ensure we can change the signature of a cached function if we upgrade the version"""

    import outlines.caching

    def simulate_restart_outlines():
        # clearing in-memory lru_cache which returns the diskcache in
        # order to simulate a reload, we're not clearing the diskcache itself
        outlines.caching.get_cache.cache_clear()

    mocker.patch("outlines._version.__version__", new="0.0.0")
    simulate_restart_outlines()

    # initialize cache with signature of Tuple-of-3
    @test_cache
    def foo():
        return (1, 2, 3)

    a, b, c = foo()

    # "restart" outlines without upgrading version
    simulate_restart_outlines()

    # change signature to Tuple-of-2
    @test_cache
    def foo():
        return (1, 2)

    # assert without version upgrade, old, bad cache is used
    with pytest.raises(ValueError):
        a, b = foo()

    # "restart" outlines WITH version upgrade
    mocker.patch("outlines._version.__version__", new="0.0.1")
    simulate_restart_outlines()

    # change signature to Tuple-of-2
    @test_cache
    def foo():
        return (1, 2)

    # assert with version upgrade, old cache is invalidated and new cache is used
    a, b = foo()


def test_cache_disabled_decorator(test_cache):
    """Ensure cache can be disabled in a local scope"""

    from outlines.caching import cache_disabled

    mock = unittest.mock.MagicMock()

    @test_cache
    def fn():
        mock()
        return 1

    # first call isn't cached
    fn()
    assert mock.call_count == 1

    # second call doesn't run fn, uses cache
    fn()
    assert mock.call_count == 1

    # cache_disabled decorator disables cache within scope
    with cache_disabled():
        fn()
    assert mock.call_count == 2  # called once in cache_disabled scope

    # scope has exited, cache is enabled again
    fn()
    assert mock.call_count == 2


@pytest.mark.asyncio
async def test_cache_disabled_isolated_across_asyncio_tasks(test_cache):
    """Ensure cache_disabled only affects the current asyncio task context."""

    from outlines.caching import cache_disabled

    calls = 0

    @test_cache
    async def fn(x):
        nonlocal calls
        calls += 1
        return x

    # Warm the cache
    assert await fn(1) == 1
    assert calls == 1

    a_entered = asyncio.Event()
    b_checked = asyncio.Event()

    async def task_a():
        with cache_disabled():
            a_entered.set()
            await b_checked.wait()
            assert await fn(1) == 1

    async def task_b():
        await a_entered.wait()
        # Task B did not enter cache_disabled, so it must hit the cache.
        assert await fn(1) == 1
        assert calls == 1
        b_checked.set()

    await asyncio.gather(task_a(), task_b())
    assert calls == 2

    # Cache remains enabled after both tasks complete
    assert await fn(1) == 1
    assert calls == 2


@pytest.mark.asyncio
async def test_cache_disabled_overlapping_asyncio_tasks(test_cache):
    """Ensure overlapping and nested cache_disabled scopes restore cleanly."""

    from outlines.caching import cache_disabled

    calls = 0

    @test_cache
    async def fn(x):
        nonlocal calls
        calls += 1
        return x

    assert await fn(1) == 1
    assert calls == 1

    a_entered = asyncio.Event()
    b_entered = asyncio.Event()
    a_exited = asyncio.Event()

    async def task_a():
        with cache_disabled():
            with cache_disabled():
                a_entered.set()
                await b_entered.wait()
            # Still inside outer cache_disabled scope
            assert await fn(1) == 1
        a_exited.set()

    async def task_b():
        await a_entered.wait()
        with cache_disabled():
            b_entered.set()
            await a_exited.wait()
            # Still inside task_b's cache_disabled scope after task_a exited
            assert await fn(1) == 1

    await asyncio.gather(task_a(), task_b())
    assert calls == 3

    # Cache is enabled again once both scopes have exited
    assert await fn(1) == 1
    assert calls == 3


def test_cache_disabled_preserves_global_disable_cache(test_cache):
    """Exiting cache_disabled must not re-enable a globally disabled cache."""

    import outlines
    from outlines.caching import cache_disabled

    calls = 0

    @test_cache
    def fn(x):
        nonlocal calls
        calls += 1
        return x

    assert fn(1) == 1
    assert calls == 1

    with cache_disabled():
        outlines.disable_cache()

    assert fn(1) == 1
    assert calls == 2


@pytest.mark.asyncio
async def test_cache_disabled_thread_and_executor_context(test_cache):
    """Pin thread and executor context inheritance for cache_disabled."""

    from outlines.caching import cache_disabled

    calls = 0

    @test_cache
    def fn(x):
        nonlocal calls
        calls += 1
        return x

    # Warm the cache
    assert fn(1) == 1
    assert calls == 1

    loop = asyncio.get_running_loop()
    with cache_disabled():
        # Plain executor workers start with their own context and still hit the cache
        with ThreadPoolExecutor(max_workers=1) as executor:
            assert executor.submit(fn, 1).result() == 1
            assert calls == 1

            # Explicitly copying the context propagates cache_disabled to the worker
            ctx = contextvars.copy_context()
            assert executor.submit(ctx.run, fn, 1).result() == 1
            assert calls == 2

        assert await loop.run_in_executor(None, fn, 1) == 1
        assert calls == 2

        # asyncio.to_thread copies the current context automatically
        assert await asyncio.to_thread(fn, 1) == 1
        assert calls == 3

    # Cache remains enabled after exiting the block
    assert fn(1) == 1
    assert calls == 3


@pytest.fixture
def temp_cache_dir():
    import os
    import tempfile

    import outlines.caching

    with tempfile.TemporaryDirectory() as tempdir:
        os.environ["OUTLINES_CACHE_DIR"] = tempdir
        outlines.caching.get_cache.cache_clear()
        reload(outlines)
        cache_status = outlines.caching._caching_enabled
        try:
            outlines.caching._caching_enabled = True
            yield
        finally:
            outlines.caching._caching_enabled = cache_status
