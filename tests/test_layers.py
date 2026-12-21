"""RoPE geometry. A wrong rotation would still pass the causality and decode tests."""

import torch

from flattnres.layers import RotaryEmbedding, apply_rope


def test_rope_score_depends_only_on_relative_position() -> None:
    hd = 16
    rope = RotaryEmbedding(hd, max_seq_len=32, theta=10000.0)
    q, k = torch.randn(hd), torch.randn(hd)

    def score(m: int, n: int) -> float:
        return float(apply_rope(q[None], rope(m, 1)) @ apply_rope(k[None], rope(n, 1)).T)

    assert abs(score(5, 2) - score(8, 5)) < 1e-4  # offset 3
    assert abs(score(10, 4) - score(7, 1)) < 1e-4  # offset 6
    assert abs(score(5, 2) - score(10, 4)) > 1e-3  # different offsets differ
