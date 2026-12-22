"""The flat trunk: the depth-attention read that keeps its parallel groups distinct, and
the plain trunk staying what it was before the hybrid variants were added."""

import torch

from flattnres.config import ModelConfig
from flattnres.flat import DepthAttention, FlatTrunk


def test_zero_init_reads_the_uniform_average_of_the_pool() -> None:
    G, d = 4, 16
    pool = torch.randn(2, 5, 7, d)  # (B, T, P, d)
    read = DepthAttention(G, d)(pool)  # fresh module: zero-init queries
    expected = pool.mean(dim=2, keepdim=True).expand(-1, -1, G, -1)
    torch.testing.assert_close(read, expected)


def test_distinct_queries_read_distinct_inputs() -> None:
    G, d = 3, 16
    attn = DepthAttention(G, d)
    with torch.no_grad():
        attn.depth_query.normal_(std=3.0)
    read = attn(torch.randn(1, 4, 9, d))  # (1, 4, G, d)
    for a in range(G):
        for b in range(a + 1, G):
            assert not torch.allclose(read[:, :, a], read[:, :, b])


def test_plain_flat_trunk_keeps_its_parameters_and_function() -> None:
    # No group schedule and no stem must stay the trunk that trained the sweep, so its
    # checkpoints still load and compute the same. Names and outputs were recorded with the
    # flat trunk at commit 8fe7569, before the hybrid variants existed.
    cfg = ModelConfig("flat", 8, n_heads=2, d_ff=12, n_layers=3, groups=2, max_seq_len=8)
    trunk = FlatTrunk(cfg)
    shapes = {name: tuple(p.shape) for name, p in trunk.named_parameters()}
    assert shapes == {
        "layers.0.read.depth_query": (2, 8),
        "layers.0.norm.weight": (8,),
        "layers.0.block.w_qkv": (2, 8, 24),
        "layers.0.block.w_out": (2, 8, 8),
        "layers.1.read.depth_query": (2, 8),
        "layers.1.norm.weight": (8,),
        "layers.1.block.w_gate_up": (2, 8, 24),
        "layers.1.block.w_down": (2, 12, 8),
        "layers.2.read.depth_query": (2, 8),
        "layers.2.norm.weight": (8,),
        "layers.2.block.w_qkv": (2, 8, 24),
        "layers.2.block.w_out": (2, 8, 8),
        "readout.depth_query": (1, 8),
        "final_norm.weight": (8,),
    }
    with torch.no_grad():  # deterministic weights and input, independent of the init order
        for i, (_, p) in enumerate(sorted(trunk.named_parameters())):
            p.copy_(0.5 * torch.cos(0.7 * torch.arange(p.numel()) + i).view_as(p))
        x = torch.sin(0.3 * torch.arange(5 * 8, dtype=torch.float32)).view(1, 5, 8)
        out = trunk(x)
    first = [0.702541, 0.252154, -0.031907, 0.301268, 0.656975, 0.408932, -0.031747, 0.106382]
    last = [0.363017, -0.065005, -0.091212, 0.405202, 0.730207, 0.446102, 0.023792, 0.058658]
    torch.testing.assert_close(out[0, 0], torch.tensor(first), rtol=0, atol=1e-5)
    torch.testing.assert_close(out[0, -1], torch.tensor(last), rtol=0, atol=1e-5)
