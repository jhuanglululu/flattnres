import numpy as np
import pytest
import torch

from flattnres.data import open_split, to_tokens, train_batch, val_batches
from flattnres.tokenizer import EOT, eot_id, load_tokenizer


def test_train_windows_are_contiguous_in_bounds_and_shifted():
    # token value == position, so every window must be a run of consecutive integers
    n, seq_len = 50, 8
    tokens = np.arange(n, dtype=np.uint16)
    x, y = train_batch(tokens, 256, seq_len, torch.Generator().manual_seed(0))
    assert x.shape == y.shape == (256, seq_len) and x.dtype == torch.int64
    assert torch.equal(x[:, 1:] - x[:, :-1], torch.ones(256, seq_len - 1, dtype=torch.int64))
    assert torch.equal(y, x + 1)
    assert x.min() == 0 and y.max() == n - 1  # both ends reachable, never past the end


def test_train_batch_needs_seq_len_plus_one_tokens():
    one_window = np.arange(5, dtype=np.uint16)
    x, y = train_batch(one_window, 3, 4, torch.Generator().manual_seed(0))
    assert x.tolist() == [[0, 1, 2, 3]] * 3 and y.tolist() == [[1, 2, 3, 4]] * 3
    with pytest.raises(ValueError):
        train_batch(one_window[:4], 1, 4, torch.Generator())


def test_val_batches_are_fixed_non_overlapping_windows():
    tokens = np.arange(10, dtype=np.uint16)
    batches = [(x.tolist(), y.tolist()) for x, y in val_batches(tokens, 2, 3)]
    assert batches == [
        ([[0, 1, 2], [3, 4, 5]], [[1, 2, 3], [4, 5, 6]]),
        ([[6, 7, 8]], [[7, 8, 9]]),
    ]


def test_uint16_round_trip_through_disk(tmp_path):
    ids = [0, 1, 8191, 65535]
    to_tokens(ids).tofile(tmp_path / "train.bin")
    assert open_split(tmp_path, "train").tolist() == ids
    for bad in ([65536], [-1]):
        with pytest.raises(ValueError):
            to_tokens(bad)


def test_committed_tokenizer_is_lossless_and_eot_only_by_id():
    tok = load_tokenizer()
    text = f"Café ünïcode 你好 🙂\n\ttabs  and   spaces {EOT} 12345.6789"
    ids = tok.encode(text).ids
    assert tok.decode(ids, skip_special_tokens=False) == text
    assert eot_id(tok) not in ids


@pytest.mark.parametrize("digits", ["0", "42", "2026", "3141592653589793", "000111"])
def test_committed_tokenizer_splits_every_digit(digits):
    tok = load_tokenizer()
    for text in (digits, f"x={digits}.", f" {digits} apples"):
        pieces = [tok.decode([i]) for i in tok.encode(text).ids]
        assert [p for p in pieces if any(c.isdigit() for c in p)] == list(digits)
