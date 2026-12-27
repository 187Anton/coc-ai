"""Run independent battles in separate processes, each with its own engine.

Python work (observations, controller, JSON decoding) holds the GIL, so threads
that share one process gain little. Each worker process here starts its own
engine connection once and keeps per-process caches, for example prepared
setups. Results are returned in task order, independent of completion order.

Tasks must be independent: a task may not read results of other tasks and must
derive all randomness from its own arguments (see task_seed). Worker processes
must not write to the training archive; the parent stays the only writer.

    with RolloutPool(4, engine_factory) as pool:
        results = pool.map(play_one, tasks)

workers=1 runs the same functions in the calling process, without subprocesses.
"""
import multiprocessing
import os
import traceback
from concurrent.futures import FIRST_EXCEPTION, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import util

import numpy as np

THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def task_seed(base_seed, *keys):
    """A deterministic 63-bit seed for one task, independent of worker assignment."""
    words = [int(base_seed) & 0xFFFFFFFF]
    for key in keys:
        if isinstance(key, str):
            words.extend(key.encode())
        else:
            words.append(int(key) & 0xFFFFFFFF)
    return int(np.random.SeedSequence(words).generate_state(1, dtype=np.uint64)[0]) >> 1


class WorkerContext:
    """What a task function receives: the engine and a cache owned by the process."""

    def __init__(self, engine, index):
        self.engine = engine
        self.cache = {}
        self.index = index


class TaskError(RuntimeError):
    """A task raised an exception. The message contains the task index and traceback."""


class WorkerLost(RuntimeError):
    """A worker process ended unexpectedly. Unfinished task indices are listed."""


_CONTEXT = None


def _limit_threads(threads):
    for name in THREAD_VARIABLES:
        os.environ[name] = str(threads)
    try:
        import torch
        torch.set_num_threads(threads)
    except ImportError:
        pass


def _start(engine_factory, threads):
    global _CONTEXT
    _limit_threads(threads)
    engine = engine_factory()
    engine.__enter__()
    _CONTEXT = WorkerContext(engine, os.getpid())
    # multiprocessing children leave through os._exit; Finalize still runs.
    util.Finalize(None, engine.__exit__, args=(None, None, None), exitpriority=10)


def _run(function, index, task):
    try:
        return index, function(_CONTEXT, task)
    except BaseException as error:  # noqa: BLE001  (reported with the task index)
        raise TaskError(f"Task {index} failed: {type(error).__name__}: {error}\n{traceback.format_exc()}") from None


class RolloutPool:
    """Persistent worker processes with one engine each.

    engine_factory: a picklable callable without arguments that returns an engine
    context manager, for example functools.partial(Engine, 1).
    threads: PyTorch and BLAS threads per process, 1 avoids oversubscription.
    """

    def __init__(self, workers, engine_factory, *, threads=1, start_method="spawn"):
        if workers < 1:
            raise ValueError("At least one worker is required")
        self.workers = workers
        self._executor = None
        self._inline = None
        if workers == 1:
            _limit_threads(threads)
            engine = engine_factory()
            engine.__enter__()
            self._inline = WorkerContext(engine, os.getpid())
        else:
            context = multiprocessing.get_context(start_method)
            self._executor = ProcessPoolExecutor(workers, mp_context=context, initializer=_start,
                                                 initargs=(engine_factory, threads))

    def __enter__(self):
        return self

    def __exit__(self, *errors):
        self.close()

    def warm_up(self, function, tasks):
        """Run one task per worker so that start-up costs are excluded from later timing."""
        return self.map(function, tasks[: self.workers])

    def map(self, function, tasks):
        """Results of function(context, task) in task order.

        A failing task raises TaskError after the other running tasks were
        cancelled. A lost worker raises WorkerLost. No result is dropped silently.
        """
        tasks = list(tasks)
        if self._inline is not None:
            results = []
            for index, task in enumerate(tasks):
                try:
                    results.append(function(self._inline, task))
                except BaseException as error:  # noqa: BLE001
                    raise TaskError(f"Task {index} failed: {type(error).__name__}: {error}\n"
                                    f"{traceback.format_exc()}") from None
            return results
        futures = {self._executor.submit(_run, function, index, task): index for index, task in enumerate(tasks)}
        done, pending = wait(futures, return_when=FIRST_EXCEPTION)
        results = [None] * len(tasks)
        finished = set()
        failure = None
        for future in done:
            try:
                index, value = future.result()
            except BrokenProcessPool:
                failure = failure or WorkerLost
                continue
            except TaskError as error:
                failure = failure if isinstance(failure, TaskError) else error
                continue
            results[index] = value
            finished.add(index)
        if pending or failure is not None:
            for future in pending:
                future.cancel()
            missing = sorted(set(range(len(tasks))) - finished)
            if isinstance(failure, TaskError):
                raise failure
            self.close()
            raise WorkerLost(f"A worker process ended. Unfinished tasks: {missing}")
        return results

    def close(self):
        if self._executor is not None:
            executor, self._executor = self._executor, None
            executor.shutdown(wait=True, cancel_futures=True)
        if self._inline is not None:
            context, self._inline = self._inline, None
            context.engine.__exit__(None, None, None)
