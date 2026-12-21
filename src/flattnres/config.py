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
    """

    arch: Arch
    d_model: int
    n_heads: int
    d_ff: int
    n_layers: int
    groups: int = 1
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

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def n_blocks(self) -> int:
        """Attention plus MLP blocks in the trunk."""
        return self.n_layers * self.groups

    @property
    def layer_kinds(self) -> list[BlockKind]:
        """Kind of each layer: attn, mlp, attn, mlp, ..."""
        return ["attn" if i % 2 == 0 else "mlp" for i in range(self.n_layers)]
