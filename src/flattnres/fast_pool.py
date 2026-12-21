"""Fast training path "pool": a preallocated pool buffer with a gather-style backward.

All pool entries of one forward live in one buffer ``buf`` of shape (capacity, N, d),
N = B * T tokens, entry-major. Entries are written once and never change. The buffer
is not tracked by autograd; two custom Functions own its gradient:

- ``_Append`` writes rms_normalize(y) for a chunk of new entries (the input entry, then
  each layer's G outputs) and returns an empty *handle* tensor.
- ``_Read`` is one depth read. It takes the handles of every chunk it reads as inputs.
  Its backward computes nothing: it stores the incoming dO and r = dO . O for later.

Each chunk's gradient is assembled once, in that chunk's ``_Append`` backward, from the
stored dO of every query that read it, fused with the RMS-normalize backward:

    dA = dO . v,   dS = a (dA - r),   dv = sum_q a dO_q + dS q_q / sqrt(d),
    dq_q += sum over tokens and entries of dS v / sqrt(d)

so no pool-sized partial gradient is ever written or summed by the autograd engine.

Ordering comes from the graph: every read of chunk c has c's handle as an input, so the
engine runs c's ``_Append`` backward only after the backward of every read of c. The
input entry is read by every query, so its ``_Append`` runs last; it takes all depth
queries as inputs and returns their finished gradients.

The Functions share Python state (the stored dO) across autograd nodes, which
torch.compile cannot trace, so the pool's methods are compiler-disabled: each call is
a graph break and runs eagerly, while the blocks between them still compile.

Shapes: B batch, T sequence, N = B * T, G queries of one read, P entries written so far,
C entries in one chunk, Q stacked query rows of all reads.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, cast

import torch

from .layers import NORM_EPS, KVCache, compute_dtype

if TYPE_CHECKING:
    from .flat import FlatLayer, FlatTrunk


class DepthPool:
    """The pool of one forward pass.

    x:        (B, T, d) trunk input; entry 0 is rms_normalize(x).
    queries:  every depth query that will read this pool, in read order, each (G_i, d).
              ``read(i, ...)`` uses ``queries[i]``; reads happen in order 0, 1, 2, ...
    capacity: total entries, 1 + the sum of all appended chunk sizes.
    """

    @torch.compiler.disable
    def __init__(self, x: torch.Tensor, queries: list[torch.Tensor], capacity: int) -> None:
        B, T, d = x.shape
        self.B, self.T, self.N, self.d = B, T, B * T, d
        self.dtype = compute_dtype(x)  # entries and matmuls
        self.acc = torch.promote_types(self.dtype, torch.float32)  # softmax side
        self.scale = 1.0 / math.sqrt(d)
        self.queries = queries
        self.row_start = [0]  # queries[i] owns stacked rows row_start[i] .. row_start[i+1]
        for q in queries:
            self.row_start.append(self.row_start[-1] + q.shape[0])
        Q = self.row_start[-1]
        dev = x.device
        self.buf = torch.empty(capacity, self.N, d, device=dev, dtype=self.dtype)
        # Per query row, over entries: softmax weights a and scaled scores z = q . v / sqrt(d).
        self.weights = torch.empty(self.N, Q, capacity, device=dev, dtype=self.acc)
        self.scores = torch.empty(self.N, Q, capacity, device=dev, dtype=self.acc)
        self.n_entries = 0
        self.n_reads = 0
        # Backward-time state, filled by _Read backward and consumed by _Append backward.
        # Rows of a read whose output got no gradient stay zero.
        self.d_out: torch.Tensor | None = None  # (N, Q, d)
        self.r: torch.Tensor | None = None  # (N, Q)
        self.d_query: torch.Tensor | None = None  # (Q, d)

    @torch.compiler.disable
    def append_input(self, x: torch.Tensor) -> torch.Tensor:
        """Write entry 0 from the input x (B, T, d); returns its handle."""
        (handle,) = _Append.apply(self, x.unsqueeze(2), *self.queries)
        return handle

    @torch.compiler.disable
    def append(self, y: torch.Tensor) -> torch.Tensor:
        """Write rms_normalize(y) for y (B, T, C, d) as C new entries; returns a handle."""
        (handle,) = _Append.apply(self, y)
        return handle

    @torch.compiler.disable
    def read(self, i: int, handles: list[torch.Tensor]) -> torch.Tensor:
        """queries[i] reads every entry written so far -> (B, T, G_i, d)."""
        if i != self.n_reads:
            raise ValueError(f"reads must come in order; expected query {self.n_reads}, got {i}")
        self.n_reads += 1
        return _Read.apply(self, i, self.queries[i], *handles)

    def _backward_state(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.d_out is None or self.r is None or self.d_query is None:
            Q, dev = self.row_start[-1], self.buf.device
            self.d_out = torch.zeros(self.N, Q, self.d, device=dev, dtype=self.dtype)
            self.r = torch.zeros(self.N, Q, device=dev, dtype=self.acc)
            self.d_query = torch.zeros(Q, self.d, device=dev, dtype=self.acc)
        return self.d_out, self.r, self.d_query


class _Append(torch.autograd.Function):
    """Inputs (pool, y (B, T, C, d), *queries); queries only for the input entry."""

    @staticmethod
    def forward(ctx: Any, pool: DepthPool, y: torch.Tensor, *queries: torch.Tensor):
        B, T, C, d = y.shape
        first = pool.n_entries
        with torch.autocast(pool.buf.device.type, enabled=False):
            yg = y.permute(2, 0, 1, 3).reshape(C, pool.N, d).to(pool.acc)  # entry-major
            rstd = torch.rsqrt(yg.pow(2).mean(-1, keepdim=True) + NORM_EPS)  # (C, N, 1)
            pool.buf[first : first + C] = yg * rstd
        pool.n_entries = first + C
        ctx.pool, ctx.first, ctx.y_dtype = pool, first, y.dtype
        ctx.first_row = pool.row_start[pool.n_reads]  # rows that read this chunk start here
        ctx.is_input = bool(queries)
        ctx.save_for_backward(rstd)
        ctx.set_materialize_grads(False)
        return (y.new_empty(0),)

    @staticmethod
    def backward(ctx: Any, *grads: torch.Tensor | None):
        pool: DepthPool = ctx.pool
        (rstd,) = ctx.saved_tensors
        lo, hi = ctx.first_row, pool.row_start[pool.n_reads]
        C = rstd.shape[0]
        N, d, dtype = pool.N, pool.d, pool.dtype
        with torch.autocast(pool.buf.device.type, enabled=False):
            d_out, r, d_query = pool._backward_state()
            v = pool.buf[ctx.first : ctx.first + C]  # (C, N, d) normalized entries
            q = torch.cat([t.detach() for t in pool.queries]).to(dtype)[lo:hi]  # (Qc, d)
            dO = d_out[:, lo:hi]  # (N, Qc, d)
            a = pool.weights[:, lo:hi, ctx.first : ctx.first + C]  # (N, Qc, C)
            z = pool.scores[:, lo:hi, ctx.first : ctx.first + C]
            dA = (dO @ v.permute(1, 2, 0)).to(pool.acc)  # (N, Qc, C)
            dS = a * (dA - r[:, lo:hi].unsqueeze(-1))
            d_query[lo:hi] += pool.scale * (
                dS.to(dtype).permute(1, 2, 0).reshape(hi - lo, C * N) @ v.reshape(C * N, d)
            )
            dv = a.transpose(1, 2).to(dtype) @ dO  # (N, C, d), value path
            dv += (dS.transpose(1, 2) * pool.scale).to(dtype) @ q  # key path
            # RMS-normalize backward: dy = rstd (dv - v (dv . v) / d), where
            # dv . v = sum over reads of a dA + dS z (no extra pass over dv).
            dv_dot_v = (a * dA + dS * z).sum(1)  # (N, C)
            rs = rstd.squeeze(-1).t()  # (N, C)
            dy = rs.unsqueeze(-1) * (dv - v.transpose(0, 1) * (dv_dot_v / d).unsqueeze(-1))
            dy = dy.reshape(pool.B, pool.T, C, d).to(ctx.y_dtype)
        if not ctx.is_input:
            return None, dy
        d_queries = [
            d_query[pool.row_start[i] : pool.row_start[i + 1]].to(t.dtype)
            for i, t in enumerate(pool.queries)
        ]
        pool.d_out = pool.r = pool.d_query = None
        return (None, dy, *d_queries)


class _Read(torch.autograd.Function):
    """Inputs (pool, i, query (G, d), *handles of the chunks read) -> (B, T, G, d)."""

    @staticmethod
    def forward(ctx: Any, pool: DepthPool, i: int, query: torch.Tensor, *handles: torch.Tensor):
        G, d = query.shape
        P, N = pool.n_entries, pool.N
        rows = slice(pool.row_start[i], pool.row_start[i] + G)
        with torch.autocast(pool.buf.device.type, enabled=False):
            v = pool.buf[:P]  # (P, N, d)
            q = (query.detach() * pool.scale).to(pool.dtype)
            z = (v.reshape(P * N, d) @ q.t()).view(P, N, G).permute(1, 2, 0)  # (N, G, P)
            pool.scores[:, rows, :P] = z
            a = torch.softmax(z.to(pool.acc), dim=-1)
            pool.weights[:, rows, :P] = a
            out = a.to(pool.dtype) @ v.transpose(0, 1)  # (N, G, d)
        ctx.pool, ctx.rows, ctx.n_inputs = pool, rows, 3 + len(handles)
        ctx.save_for_backward(out)
        return out.view(pool.B, pool.T, G, d)

    @staticmethod
    def backward(ctx: Any, *grads: torch.Tensor):
        pool: DepthPool = ctx.pool
        (out,) = ctx.saved_tensors
        d_out, r, d_query = pool._backward_state()
        G = out.shape[1]
        with torch.autocast(pool.buf.device.type, enabled=False):
            dO = grads[0].reshape(pool.N, G, pool.d)
            d_out[:, ctx.rows] = dO
            r[:, ctx.rows] = (dO.to(pool.acc) * out.to(pool.acc)).sum(-1)
        return (None,) * ctx.n_inputs


def flat_forward(
    trunk: FlatTrunk, x: torch.Tensor, caches: list[KVCache] | None = None
) -> torch.Tensor:
    """``FlatTrunk.forward`` with the pool in one preallocated buffer."""
    start = 0 if caches is None else caches[0].seq_len
    rope = trunk.rope(start, x.shape[1])
    layers = cast("list[FlatLayer]", list(trunk.layers))
    queries = [layer.read.depth_query for layer in layers] + [trunk.readout.depth_query]
    pool = DepthPool(x, queries, capacity=1 + trunk.cfg.n_blocks)
    handles = [pool.append_input(x)]
    for i, layer in enumerate(layers):
        out = layer.run_block(pool.read(i, handles), rope, None if caches is None else caches[i])
        handles.append(pool.append(out))
    final = pool.read(len(layers), handles).squeeze(2)
    return trunk.final_norm(final)
