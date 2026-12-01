"""Section 2 · ways to run N tasks.  YOU EDIT THIS FILE.

Every runner takes the same arguments and returns the list of results in task order:
    run_xxx(fn, tasks, n) -> list
where `tasks` is a list of tuples of ints and `fn(*task)` does one unit of work.

Status:
    run_sequential   given
    run_threads      given
    run_processes    given, but it does NOT work yet on Windows/macOS (or with spawn). Find out why.
    run_async        TODO (IO work only: use the async variant of W3)
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor


def run_sequential(fn, tasks, n=1):
    return [fn(*t) for t in tasks]


def run_threads(fn, tasks, n):
    with ThreadPoolExecutor(max_workers=n) as ex:
        return list(ex.map(lambda t: fn(*t), tasks))


def run_processes(fn, tasks, n):
    # A lambda cannot be pickled, so it cannot be sent to a spawned child. Send the
    # module-level function itself and unpack each task tuple into its arguments with
    # zip(*tasks): ex.map(fn, [a1, a2, ...], [b1, b2, ...]) calls fn(a1, b1), fn(a2, b2), ...
    # ex.map keeps results in task order.
    with ProcessPoolExecutor(max_workers=n) as ex:
        return list(ex.map(fn, *zip(*tasks)))


async def run_async(afn, tasks, n):
    """Run `afn(*task)` coroutines with at most n in flight. Return results in task order."""
    sem = asyncio.Semaphore(n)          # caps concurrency at n requests in flight

    async def one(t):
        async with sem:
            return await afn(*t)

    # gather returns results in the order the coroutines were passed, not completion order
    return await asyncio.gather(*(one(t) for t in tasks))


RUNNERS = {"sequential": run_sequential, "threads": run_threads, "processes": run_processes}
