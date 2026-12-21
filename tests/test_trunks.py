"""Properties both trunks must have: causality, cached decode equal to a full forward,
and finite gradients everywhere."""

import pytest
import torch
import torch.nn.functional as F

from flattnres.config import ModelConfig
from flattnres.model import LanguageModel, build_trunk

VOCAB = 64

# Tiny configs: each arch with 6 blocks, small enough to run in milliseconds on CPU.
TINY = {
    "baseline": ModelConfig("baseline", d_model=32, n_heads=4, d_ff=48, n_layers=6, max_seq_len=32),
    "flat": ModelConfig(
        "flat", d_model=32, n_heads=4, d_ff=48, n_layers=3, groups=2, max_seq_len=32
    ),
}


def randomize_depth_queries(model: torch.nn.Module) -> None:
    """Move depth queries off their zero init so the pool reads are not plain averages."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("depth_query"):
                p.normal_()


ARCHS = sorted(TINY)


@pytest.mark.parametrize("arch", ARCHS)
def test_future_positions_do_not_change_past_outputs(arch: str) -> None:
    trunk = build_trunk(TINY[arch])
    randomize_depth_queries(trunk)
    T, j = 16, 9
    x = torch.randn(2, T, TINY[arch].d_model)
    x_changed = x.clone()
    x_changed[:, j:] = torch.randn_like(x_changed[:, j:])
    with torch.no_grad():
        out, out_changed = trunk(x), trunk(x_changed)
    torch.testing.assert_close(out[:, :j], out_changed[:, :j])
    assert not torch.allclose(out[:, j], out_changed[:, j])


@pytest.mark.parametrize("arch", ARCHS)
def test_cached_decode_matches_full_forward(arch: str) -> None:
    # Prefill, then single tokens and multi-token chunks, against one full pass.
    model = LanguageModel(TINY[arch], VOCAB).eval()
    randomize_depth_queries(model)
    chunks = [5, 1, 3, 1, 1, 2, 3]
    tokens = torch.randint(0, VOCAB, (2, sum(chunks)))
    with torch.no_grad():
        full = model(tokens)
        caches = model.new_caches()
        pieces = [model(part, caches) for part in tokens.split(chunks, dim=1)]
    torch.testing.assert_close(torch.cat(pieces, dim=1), full, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("arch", ARCHS)
def test_every_parameter_gets_a_finite_gradient(arch: str) -> None:
    model = LanguageModel(TINY[arch], VOCAB)
    tokens = torch.randint(0, VOCAB, (2, 16))
    logits = model(tokens)
    F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), tokens[:, 1:].reshape(-1)).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
    if arch == "flat":  # depth queries start at zero but must still get a learning signal
        query_grad_norm = 0.0
        for name, p in model.named_parameters():
            if name.endswith("depth_query") and p.grad is not None:
                query_grad_norm += p.grad.norm().item()
        assert query_grad_norm > 0
