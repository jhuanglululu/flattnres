"""Model configuration shared by the baseline and the flat trunk."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Arch = Literal["baseline", "flat"]
BlockKind = Literal["attn", "mlp"]


@dataclass(frozen=True)
class ModelConfig:
    """Shape of a trunk.

    A *block* is one attention or one MLP sublayer. Both architectures stack layers
    that alternate attn, mlp, attn, ...:

    - ``baseline``: each layer is a single block, so ``n_layers`` counts blocks and
      must be even (24 blocks = 12 x [attn, mlp]). ``groups`` must be 1.
    - ``flat``: each layer holds ``groups`` parallel blocks of the same kind, so the
      trunk has ``n_layers * groups`` blocks. ``n_heads`` is per group.

    Two optional fields make hybrid flat trunks (see flat.py). Their defaults give the
    plain flat trunk:

    - ``group_schedule``: the number of groups of each layer, replacing the single
      ``groups`` (which must then stay 1). The trunk has ``sum(group_schedule)`` blocks.
    - ``stem_layers``: the first ``stem_layers`` layers form a plain pre-norm residual
      stack. Each of them is one wide block with its G groups' weights merged: attention
      with ``G * n_heads`` heads, SwiGLU with ``G * d_ff`` hidden units.
    """

    arch: Arch
    d_model: int
    n_heads: int
    d_ff: int
    n_layers: int
    groups: int = 1
    group_schedule: tuple[int, ...] | None = None
    stem_layers: int = 0
    max_seq_len: int = 1024
    rope_theta: float = 10000.0

    def __post_init__(self) -> None:
        for name in ("d_model", "n_heads", "d_ff", "n_layers", "groups", "max_seq_len"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        if self.arch not in ("baseline", "flat"):
            raise ValueError(f"unknown arch {self.arch!r}")
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={self.d_model} is not divisible by n_heads={self.n_heads}")
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim={self.head_dim} must be even for RoPE")
        if self.arch == "baseline":
            if self.groups != 1:
                raise ValueError("baseline has no groups; set groups=1")
            if self.n_layers % 2 != 0:
                raise ValueError("baseline n_layers counts blocks and must be even")
            if self.group_schedule is not None or self.stem_layers != 0:
                raise ValueError("group_schedule and stem_layers are flat-only")
        if self.group_schedule is not None:
            if self.groups != 1:
                raise ValueError("group_schedule replaces groups; leave groups at 1")
            if len(self.group_schedule) != self.n_layers:
                raise ValueError(f"group_schedule needs one entry per layer ({self.n_layers})")
            if min(self.group_schedule) < 1:
                raise ValueError("every layer needs at least one group")
        if not 0 <= self.stem_layers < self.n_layers:
            raise ValueError("stem_layers must leave at least one flat layer")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def n_blocks(self) -> int:
        """Attention plus MLP blocks in the trunk (a stem layer counts its merged groups)."""
        return sum(self.layer_groups)

    @property
    def layer_groups(self) -> tuple[int, ...]:
        """Groups of each layer: ``group_schedule``, or ``groups`` everywhere."""
        return self.group_schedule or (self.groups,) * self.n_layers

    @property
    def layer_kinds(self) -> list[BlockKind]:
        """Kind of each layer: attn, mlp, attn, mlp, ..."""
        return ["attn" if i % 2 == 0 else "mlp" for i in range(self.n_layers)]
