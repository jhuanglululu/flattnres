"""The fast training paths ("pool", "chunked") must compute exactly the reference flat
trunk: same logits and same gradient for every parameter, from the same weights."""

import copy

import pytest
import torch
import torch.nn.functional as F

from flattnres.config import ModelConfig
from flattnres.fast_chunked import ChunkedDepthAttention
from flattnres.fast_pool import DepthPool
from flattnres.flat import FlatTrunk
from flattnres.model import LanguageModel

FAST = ["pool", "chunked"]
VOCAB = 64
# (groups, layers): G=1, odd and even layer counts, and a wide G with few layers.
SHAPES = [(1, 3), (2, 4), (3, 5), (12, 2)]
TOLERANCE = {torch.float64: (1e-9, 1e-11), torch.float32: (1e-4, 1e-5)}  # (rtol, atol)


def _model(groups: int, n_layers: int) -> LanguageModel:
    cfg = ModelConfig("flat", 32, n_heads=4, d_ff=48, n_layers=n_layers, groups=groups)
    model = LanguageModel(cfg, VOCAB)
    with torch.no_grad():  # move off the zero init so reads are not plain averages
        for name, p in model.named_parameters():
            if name.endswith("depth_query"):
                p.normal_(std=0.5)
    return model


def _trunk(model: LanguageModel) -> FlatTrunk:
    assert isinstance(model.trunk, FlatTrunk)
    return model.trunk


def _logits_and_grads(model: LanguageModel, tokens: torch.Tensor):
    logits = model(tokens)
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), tokens[:, 1:].reshape(-1))
    loss.backward()
    return logits.detach(), {n: p.grad for n, p in model.named_parameters()}


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=["fp64", "fp32"])
@pytest.mark.parametrize(("groups", "n_layers"), SHAPES)
@pytest.mark.parametrize("impl", FAST)
def test_fast_path_matches_reference(impl, groups, n_layers, dtype) -> None:
    ref = _model(groups, n_layers).to(dtype)
    fast = copy.deepcopy(ref)
    _trunk(fast).depth_impl = impl
    tokens = torch.randint(0, VOCAB, (2, 12))
    ref_logits, ref_grads = _logits_and_grads(ref, tokens)
    logits, grads = _logits_and_grads(fast, tokens)
    rtol, atol = TOLERANCE[dtype]
    torch.testing.assert_close(logits, ref_logits, rtol=rtol, atol=atol)
    for name, ref_grad in ref_grads.items():
        assert ref_grad is not None and grads[name] is not None, name
        torch.testing.assert_close(grads[name], ref_grad, rtol=rtol, atol=atol, msg=name)


@pytest.mark.parametrize("impl", FAST)
def test_every_impl_gives_the_same_outputs_from_the_same_weights(impl) -> None:
    # Full forward and cached decode, switching the path on one model.
    model = _model(groups=3, n_layers=3).eval()
    tokens = torch.randint(0, VOCAB, (2, 10))
    with torch.no_grad():
        expected = model(tokens)
        _trunk(model).depth_impl = impl
        torch.testing.assert_close(model(tokens), expected)
        caches = model.new_caches()
        pieces = [model(part, caches) for part in tokens.split([4, 1, 3, 2], dim=1)]
    torch.testing.assert_close(torch.cat(pieces, dim=1), expected, rtol=1e-4, atol=1e-5)


def _f64(*shape: int) -> torch.Tensor:
    return torch.randn(*shape, dtype=torch.float64, requires_grad=True)


def test_chunked_depth_attention_gradcheck() -> None:
    B, T, G, d = 2, 3, 2, 6
    inputs = (_f64(G, d), _f64(B, T, 1, d), _f64(B, T, G, d), _f64(B, T, G, d))
    assert torch.autograd.gradcheck(ChunkedDepthAttention.apply, inputs)


def test_depth_pool_gradcheck() -> None:
    # A two-layer routing stack through the pool's custom Functions.
    B, T, G, d = 2, 3, 2, 6

    def stack(x, q0, q1, readout, w0, w1):
        pool = DepthPool(x, [q0, q1, readout], capacity=1 + 2 * G)
        handles = [pool.append_input(x)]
        for i, w in enumerate((w0, w1)):
            y = torch.tanh(torch.einsum("btgd,gde->btge", pool.read(i, handles), w))
            handles.append(pool.append(y))
        return pool.read(2, handles)

    inputs = (_f64(B, T, d), _f64(G, d), _f64(G, d), _f64(1, d), _f64(G, d, d), _f64(G, d, d))
    assert torch.autograd.gradcheck(stack, inputs)
