"""RoPE geometry, and RMSNorm under mixed precision."""

import warnings

import torch

from flattnres.layers import RMSNorm, RotaryEmbedding, apply_rope


def test_rope_score_depends_only_on_relative_position() -> None:
    # A wrong rotation would still pass the causality and decode tests.
    hd = 16
    rope = RotaryEmbedding(hd, max_seq_len=32, theta=10000.0)
    q, k = torch.randn(hd), torch.randn(hd)

    def score(m: int, n: int) -> float:
        return float(
            apply_rope(q[None], rope(torch.tensor([m])))
            @ apply_rope(k[None], rope(torch.tensor([n]))).T
        )

    assert abs(score(5, 2) - score(8, 5)) < 1e-4  # offset 3
    assert abs(score(10, 4) - score(7, 1)) < 1e-4  # offset 6
    assert abs(score(5, 2) - score(10, 4)) > 1e-3  # different offsets differ


def test_rmsnorm_on_bf16_input_uses_the_fused_kernel() -> None:
    # Under autocast, activations are bf16 while the norm weight stays fp32. Mixed dtypes
    # make torch fall back to an unfused kernel, which it reports with a (warn-once) warning.
    norm = RMSNorm(64)
    x = torch.randn(4, 64)
    torch.set_warn_always(True)  # report every time, not once per process
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = norm(x.to(torch.bfloat16))
    finally:
        torch.set_warn_always(False)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out.float(), norm(x), rtol=2e-2, atol=2e-2)
