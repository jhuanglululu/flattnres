"""The depth-attention read that keeps the flat trunk's parallel groups distinct."""

import torch

from flattnres.flat import DepthAttention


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
