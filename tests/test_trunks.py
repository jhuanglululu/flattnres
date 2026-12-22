"""Properties both trunks must have: causality, cached decode equal to a full forward,
and finite gradients everywhere."""

import pytest
import torch
import torch.nn.functional as F

from flattnres.config import ModelConfig
from flattnres.flat import DEPTH_IMPLS, FlatTrunk
from flattnres.model import LanguageModel, build_trunk

VOCAB = 64

# Tiny configs with 6-8 blocks, small enough to run in milliseconds on CPU: each arch, and
# the two hybrid flat trunks (a group schedule; a wide stem under flat layers).
TINY = {
    "baseline": ModelConfig("baseline", d_model=32, n_heads=4, d_ff=48, n_layers=6, max_seq_len=32),
    "flat": ModelConfig(
        "flat", d_model=32, n_heads=4, d_ff=48, n_layers=3, groups=2, max_seq_len=32
    ),
    "flat-grow": ModelConfig(
        "flat",
        d_model=32,
        n_heads=4,
        d_ff=48,
        n_layers=4,
        group_schedule=(1, 1, 2, 2),
        max_seq_len=32,
    ),
    "flat-stem": ModelConfig(
        "flat",
        d_model=32,
        n_heads=4,
        d_ff=48,
        n_layers=4,
        groups=2,
        stem_layers=2,
        max_seq_len=32,
    ),
}
FLATS = [name for name, cfg in TINY.items() if cfg.arch == "flat"]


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


# Every decode path: the baseline, and each flat trunk under each depth implementation.
DECODE_VARIANTS = [("baseline", "reference")] + [
    (name, impl) for name in FLATS for impl in DEPTH_IMPLS
]


def _decode_model(arch: str, depth_impl: str) -> LanguageModel:
    model = LanguageModel(TINY[arch], VOCAB).eval()
    if isinstance(model.trunk, FlatTrunk):
        model.trunk.depth_impl = depth_impl  # type: ignore[assignment]
    randomize_depth_queries(model)
    return model


@pytest.mark.parametrize(("arch", "depth_impl"), DECODE_VARIANTS)
def test_cached_decode_matches_full_forward(arch: str, depth_impl: str) -> None:
    # Prefill, then single tokens and multi-token chunks, against one full pass.
    model = _decode_model(arch, depth_impl)
    chunks = [5, 1, 3, 1, 1, 2, 3]
    T = sum(chunks)
    tokens = torch.randint(0, VOCAB, (2, T))
    with torch.no_grad():
        full = model(tokens)
        caches = model.new_caches(batch=2, max_len=T + 4)  # spare slots must stay masked
        pieces = [
            model(part, caches, pos)
            for part, pos in zip(tokens.split(chunks, dim=1), torch.arange(T).split(chunks))
        ]
    torch.testing.assert_close(torch.cat(pieces, dim=1), full, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize(("arch", "depth_impl"), DECODE_VARIANTS)
def test_decode_steps_compile_to_one_graph(arch: str, depth_impl: str) -> None:
    # Fixed shapes per step: a compiled decode loop must not recompile as positions advance.
    model = _decode_model(arch, depth_impl)
    caches = model.new_caches(batch=1, max_len=8)
    torch._dynamo.reset()
    step = torch.compile(model, backend="eager", fullgraph=True, dynamic=False)
    token = torch.zeros(1, 1, dtype=torch.long)
    with torch.no_grad(), torch._dynamo.config.patch(error_on_recompile=True):
        for t in range(4):
            token = step(token, caches, torch.tensor([t])).argmax(-1)


@pytest.mark.parametrize("arch", ARCHS)
def test_every_parameter_gets_a_finite_gradient(arch: str) -> None:
    model = LanguageModel(TINY[arch], VOCAB)
    tokens = torch.randint(0, VOCAB, (2, 16))
    logits = model(tokens)
    F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), tokens[:, 1:].reshape(-1)).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
    # Depth queries start at zero but must still get a learning signal.
    if TINY[arch].arch == "flat":
        query_grad_norm = 0.0
        for name, p in model.named_parameters():
            if name.endswith("depth_query") and p.grad is not None:
                query_grad_norm += p.grad.norm().item()
        assert query_grad_norm > 0
