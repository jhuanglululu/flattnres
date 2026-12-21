"""The trainer's contracts: which parameters decay, the lr schedule's shape, the run artifacts,
and that a resumed run replays the uninterrupted one exactly."""

import dataclasses
import json
import math

import numpy as np
import pytest
import torch

from flattnres.model import LanguageModel
from flattnres.presets import MODELS, RECIPES
from flattnres.tokenizer import tokenizer_hash
from flattnres.train import lr_at, param_groups, train

CFG = MODELS["tiny"]
# 12 steps of 4 x 32 tokens, in micro-batches of 2 so gradient accumulation runs too.
RECIPE = dataclasses.replace(
    RECIPES["smoke"],
    tokens=12 * 4 * 32,
    batch_size=4,
    micro_batch_size=2,
    seq_len=32,
    log_every=1,
    eval_every=4,
    ckpt_every=5,
)


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("data")
    rng = np.random.default_rng(0)
    rng.integers(0, 8192, 5000, dtype=np.uint16).tofile(path / "train.bin")
    rng.integers(0, 8192, 200, dtype=np.uint16).tofile(path / "val.bin")
    meta = {
        "vocab_size": 8192,
        "tokenizer_sha256": tokenizer_hash(),
        "val": {"tokens": 200, "bytes": 800},
    }
    (path / "meta.json").write_text(json.dumps(meta))
    return path


def _run(out_dir, data_dir, **kwargs) -> list[dict]:
    train(CFG, RECIPE, out_dir, seed=3, data_dir=data_dir, device="cpu", **kwargs)
    return [json.loads(line) for line in (out_dir / "log.jsonl").read_text().splitlines()]


@pytest.fixture(scope="module")
def full_run(tmp_path_factory, data_dir):
    out = tmp_path_factory.mktemp("full")
    return out, _run(out, data_dir)


def test_weight_decay_skips_depth_queries_and_norms() -> None:
    model = LanguageModel(CFG, 8192)
    decay, no_decay = param_groups(model, 0.1)
    assert decay["weight_decay"] == 0.1 and no_decay["weight_decay"] == 0.0
    names = {id(p): n for n, p in model.named_parameters()}
    decayed = {names[id(p)] for p in decay["params"]}
    skipped = {names[id(p)] for p in no_decay["params"]}
    assert decayed | skipped == set(names.values()) and not decayed & skipped
    assert {"embed.weight", "trunk.layers.0.block.w_qkv", "trunk.layers.1.block.w_down"} <= decayed
    assert {"trunk.layers.0.read.depth_query", "trunk.readout.depth_query"} <= skipped
    assert {"trunk.layers.0.norm.weight", "trunk.final_norm.weight"} <= skipped
    assert all(n.endswith(("depth_query", "norm.weight")) for n in skipped)


def test_lr_warms_up_then_decays_to_a_tenth() -> None:
    # 21 steps, warmup round(0.1 * 21) = 2 steps, cosine over steps 2..20.
    recipe = dataclasses.replace(RECIPE, tokens=21 * 4 * 32, lr=1.0, warmup_frac=0.1)
    lrs = [lr_at(s, recipe) for s in range(21)]
    assert lrs[:3] == [0.5, 1.0, 1.0]
    assert math.isclose(lrs[11], 0.55)  # halfway: 0.1 + 0.9 * 0.5
    assert math.isclose(lrs[20], 0.1)
    assert all(a >= b for a, b in zip(lrs[1:], lrs[2:]))


def test_run_writes_log_and_checkpoints(full_run, data_dir) -> None:
    out, log = full_run
    meta = log[0]
    assert meta["type"] == "meta" and meta["params"] == sum(
        p.numel() for p in LanguageModel(CFG, 8192).parameters()
    )
    for key in ("model", "recipe", "seed", "git_commit", "git_dirty", "torch", "device_name"):
        assert key in meta, key
    assert meta["dtype"] == "float32" and meta["compile"] is False
    train_recs = [r for r in log if r["type"] == "train"]
    assert [r["step"] for r in train_recs] == list(range(1, 13))
    for key in ("tokens", "loss", "lr", "grad_norm", "tokens_per_s", "step_time"):
        assert all(math.isfinite(r[key]) for r in train_recs), key
    evals = [r for r in log if r["type"] == "eval"]
    assert [r["step"] for r in evals] == [0, 4, 8, 12]
    # The val split holds 6 windows of 32 tokens; the eval pass reads them in batches of 2.
    assert math.isclose(evals[0]["val_bpb"], evals[0]["val_loss"] / 4 / math.log(2))
    assert abs(evals[0]["val_loss"] - math.log(8192)) < 0.1  # untrained: near uniform

    assert torch.load(out / "latest.pt", weights_only=True)["step"] == 12
    final = torch.load(out / "final.pt", weights_only=True)
    LanguageModel(CFG, final["vocab_size"]).load_state_dict(final["model"])
    with pytest.raises(FileExistsError):
        _run(out, data_dir)


def test_resume_replays_the_uninterrupted_run(full_run, data_dir, tmp_path) -> None:
    _, full_log = full_run
    first = _run(tmp_path, data_dir, stop_at=7)
    assert not (tmp_path / "final.pt").exists()
    assert [r["step"] for r in first if r["type"] == "train"][-1] == 7
    with (tmp_path / "log.jsonl").open("a") as f:  # logged after the checkpoint, then killed
        f.write(json.dumps({"type": "train", "step": 8, "loss": -1.0}) + "\n")
    log = _run(tmp_path, data_dir, resume=True)
    assert [r["type"] for r in log].count("resume") == 1

    def losses(records, kind, key):
        return [(r["step"], r[key]) for r in records if r["type"] == kind]

    assert losses(log, "train", "loss") == losses(full_log, "train", "loss")
    assert losses(log, "eval", "val_loss") == losses(full_log, "eval", "val_loss")
