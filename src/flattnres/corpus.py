"""Read FineWeb-Edu (sample-10BT) text from the Hugging Face hub, one parquet row group at a time.

Each of the 14 parquet shards holds ~726 row groups of 1000 documents (~5 MB of text). A row
group is the unit of work: worker processes read row groups with HTTP range requests, so nothing
needs to be downloaded up front. ``download=True`` instead fetches whole shards into the HF cache
first, which needs fewer hub requests and survives restarts.

The last shard is reserved for tokenizer training, so the tokenizer never sees train or val text.
"""

from __future__ import annotations

import multiprocessing as mp
import time
from collections import deque
from collections.abc import Callable, Generator, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from typing import Any

import pyarrow.parquet as pq

REPO = "HuggingFaceFW/fineweb-edu"
REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"  # pinned so the corpus cannot change
SHARDS = [f"sample/10BT/{i:03d}_00000.parquet" for i in range(14)]
TOKENIZER_SHARDS = SHARDS[-1:]
DATA_SHARDS = SHARDS[:-1]

_open_files: dict[tuple[str, bool], pq.ParquetFile] = {}


def _parquet(shard: str, download: bool) -> pq.ParquetFile:
    key = (shard, download)
    if key not in _open_files:
        if download:
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(REPO, shard, repo_type="dataset", revision=REVISION)
            _open_files[key] = pq.ParquetFile(path)
        else:
            from huggingface_hub import HfFileSystem

            remote = f"datasets/{REPO}@{REVISION}/{shard}"
            _open_files[key] = pq.ParquetFile(HfFileSystem().open(remote, "rb"))
    return _open_files[key]


def _retry[T](fn: Callable[[], T], what: str, attempts: int = 6) -> T:
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as e:  # network errors, 429s, truncated reads
            if attempt == attempts - 1:
                raise
            _open_files.clear()  # drop handles that may be in a bad state
            wait = 2**attempt
            print(f"{what}: {type(e).__name__}: {e}; retrying in {wait}s", flush=True)
            time.sleep(wait)
    raise AssertionError("unreachable")


def num_row_groups(shard: str, download: bool = False) -> int:
    return _retry(lambda: _parquet(shard, download).num_row_groups, f"open {shard}")


def read_texts(shard: str, row_group: int, download: bool = False) -> list[str]:
    """The ``text`` column of one row group, in file order."""

    def read() -> list[str]:
        table = _parquet(shard, download).read_row_group(row_group, columns=["text"])
        return table.column("text").to_pylist()

    return _retry(read, f"read {shard} row group {row_group}")


def row_groups(shards: Iterable[str], download: bool = False) -> Iterator[tuple[str, int]]:
    """``(shard, row_group)`` pairs in corpus order. Opens each shard only when reached."""
    for shard in shards:
        for rg in range(num_row_groups(shard, download)):
            yield shard, rg


def map_ordered(
    fn: Callable[..., Any],
    tasks: Iterable[tuple],
    processes: int,
    initializer: Callable[..., None] | None = None,
    initargs: tuple = (),
) -> Generator[Any]:
    """Yield ``fn(*task)`` for each task, in order, computed in ``processes`` worker processes.

    At most ``2 * processes`` tasks are in flight, so a consumer that stops early does not leave
    workers reading the rest of the corpus. Closing the generator cancels queued tasks and waits
    for running ones. (``multiprocessing.Pool.terminate`` with tasks in flight can deadlock.)
    """
    ex = ProcessPoolExecutor(
        processes, mp_context=mp.get_context("spawn"), initializer=initializer, initargs=initargs
    )
    try:
        it = iter(tasks)
        pending = deque(ex.submit(fn, *task) for task in islice(it, 2 * processes))
        while pending:
            result = pending.popleft().result()
            pending.extend(ex.submit(fn, *task) for task in islice(it, 1))
            yield result
    finally:
        ex.shutdown(wait=True, cancel_futures=True)
