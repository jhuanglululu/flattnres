"""The inference-only "buffered" depth path must compute exactly the reference flat trunk
from the same weights. Cached decode under each path is checked in test_trunks.py."""

import pytest
import torch

from flattnres.config import ModelConfig
from flattnres.flat import FlatTrunk
from flattnres.model import LanguageModel

VOCAB = 64


CONFIGS = {
    "G1": ModelConfig("flat", 32, n_heads=4, d_ff=48, n_layers=3, groups=1),
    "G3": ModelConfig("flat", 32, n_heads=4, d_ff=48, n_layers=3, groups=3),
    "G12": ModelConfig("flat", 32, n_heads=4, d_ff=48, n_layers=2, groups=12),
    "schedule": ModelConfig(
        "flat", 32, n_heads=4, d_ff=48, n_layers=4, group_schedule=(1, 3, 2, 5)
    ),
    "stem": ModelConfig("flat", 32, n_heads=4, d_ff=48, n_layers=5, groups=3, stem_layers=2),
}


@pytest.mark.parametrize("name", CONFIGS)
def test_buffered_matches_reference_from_the_same_weights(name: str) -> None:
    cfg = CONFIGS[name]
    model = LanguageModel(cfg, VOCAB).eval()
    with torch.no_grad():  # move off the zero init so reads are not plain averages
        for name, p in model.named_parameters():
            if name.endswith("depth_query"):
                p.normal_(std=0.5)
    assert isinstance(model.trunk, FlatTrunk)
    tokens = torch.randint(0, VOCAB, (2, 10))
    with torch.no_grad():
        expected = model(tokens)
        model.trunk.depth_impl = "buffered"
        torch.testing.assert_close(model(tokens), expected)
