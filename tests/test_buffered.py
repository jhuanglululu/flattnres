"""The inference-only "buffered" depth path must compute exactly the reference flat trunk
from the same weights. Cached decode under each path is checked in test_trunks.py."""

import pytest
import torch

from flattnres.config import ModelConfig
from flattnres.flat import FlatTrunk
from flattnres.model import LanguageModel

VOCAB = 64


@pytest.mark.parametrize(("groups", "n_layers"), [(1, 3), (3, 3), (12, 2)])
def test_buffered_matches_reference_from_the_same_weights(groups: int, n_layers: int) -> None:
    cfg = ModelConfig("flat", 32, n_heads=4, d_ff=48, n_layers=n_layers, groups=groups)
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
