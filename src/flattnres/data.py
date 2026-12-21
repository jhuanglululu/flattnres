"""Packed token datasets: ``datasets/<name>/{train.bin,val.bin,meta.json}``.

Each ``.bin`` is one flat stream of uint16 token ids: documents joined by the end-of-text token,
no padding. ``scripts/prepare_data.py`` writes them.

A sample is a window of ``seq_len + 1`` consecutive tokens; inputs are the first ``seq_len`` and
targets the last ``seq_len``. Training draws windows at random offsets. Validation uses fixed,
non-overlapping windows from the start of ``val.bin``, so every model is scored on the same
tokens and each val token is predicted exactly once.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch

DTYPE = np.uint16  # vocab 8192 fits; halves disk and page-cache use vs int32


def to_tokens(ids) -> np.ndarray:
    """Token ids as a uint16 array. Raises instead of silently wrapping ids >= 2**16."""
    arr = np.asarray(ids)
    if arr.size and (arr.min() < 0 or arr.max() > np.iinfo(DTYPE).max):
        raise ValueError(f"token ids out of uint16 range: [{arr.min()}, {arr.max()}]")
    return arr.astype(DTYPE)


def open_split(data_dir: str | Path, split: str) -> np.memmap:
    """The ``train`` or ``val`` token stream, memory-mapped read-only."""
    return np.memmap(Path(data_dir) / f"{split}.bin", dtype=DTYPE, mode="r")


def read_meta(data_dir: str | Path) -> dict:
    return json.loads((Path(data_dir) / "meta.json").read_text())


def _windows(tokens: np.ndarray, starts: np.ndarray, seq_len: int):
    rows = tokens[starts[:, None] + np.arange(seq_len + 1)].astype(np.int64)
    rows = torch.from_numpy(rows)
    return rows[:, :-1], rows[:, 1:]


def train_batch(
    tokens: np.ndarray, batch_size: int, seq_len: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(inputs, targets)``, each ``(batch_size, seq_len)`` int64, from uniform random offsets."""
    n_starts = len(tokens) - seq_len
    if n_starts < 1:
        raise ValueError(f"need more than {seq_len} tokens, have {len(tokens)}")
    starts = torch.randint(n_starts, (batch_size,), generator=generator).numpy()
    return _windows(tokens, starts, seq_len)


def val_batches(
    tokens: np.ndarray, batch_size: int, seq_len: int
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Fixed windows starting at 0, seq_len, 2*seq_len, ...; the last batch may be smaller."""
    n_windows = (len(tokens) - 1) // seq_len
    for first in range(0, n_windows, batch_size):
        starts = np.arange(first, min(first + batch_size, n_windows)) * seq_len
        yield _windows(tokens, starts, seq_len)
