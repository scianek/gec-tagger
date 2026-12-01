"""Run independent chunks of a corpus pass on several cores.

Both pre-training passes are CPU-bound Python over millions of lines. Chunks
stay in input order so callers can write results as they arrive.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable, Iterable, Iterator
from itertools import chain, islice
from multiprocessing import Pool
from typing import TypeVar

T = TypeVar("T")
R = TypeVar("R")


def map_chunks(func: Callable[[T], R], chunks: Iterable[T]) -> Iterator[R]:
    """func() over each chunk, in worker processes when there is work to split.

    Spawning a pool costs more than the pass itself on a corpus that fits in
    one chunk, so that case stays in this process.
    """
    workers = os.cpu_count() or 1
    chunks = iter(chunks)
    pending = list(islice(chunks, workers))
    if workers == 1 or len(pending) < 2:
        for chunk in chain(pending, chunks):
            yield func(chunk)
        return
    # imap() would otherwise queue and pickle the whole corpus up front, so
    # the producer waits for the consumer to catch up.
    gate = threading.Semaphore(workers)

    def gated() -> Iterator[T]:
        for chunk in chain(pending, chunks):
            gate.acquire()
            yield chunk

    with Pool(min(workers, len(pending))) as pool:
        for result in pool.imap(func, gated(), chunksize=1):
            gate.release()
            yield result
