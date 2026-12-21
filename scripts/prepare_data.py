"""Tokenize FineWeb-Edu into packed uint16 train/val streams under datasets/<name>/.

    uv run scripts/prepare_data.py --train-tokens 2_000_000_000            # full corpus
    uv run scripts/prepare_data.py --smoke                                 # offline, seconds

Validation is the first --val-tokens worth of whole documents in corpus order; training is the
documents after them, truncated to exactly --train-tokens. Both come from the data shards, which
exclude the tokenizer's shard. Row groups are read and tokenized in parallel worker processes and
written in corpus order, so the output depends only on the token budgets and the tokenizer.

A run is not resumable, but it is cheap to repeat. meta.json is written last; a directory without
it is incomplete. Use --download to fetch whole shards into the HF cache instead of range-reading
them, which makes far fewer hub requests and keeps the downloads across restarts.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from contextlib import closing
from itertools import chain
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from flattnres import corpus
from flattnres.data import to_tokens
from flattnres.tokenizer import TOKENIZER_PATH, eot_id, load_tokenizer, tokenizer_hash

ROOT = Path(__file__).resolve().parents[1]

Docs = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def encode_docs(tok: Tokenizer, texts: list[str]) -> Docs:
    """Tokens of all docs, each followed by EOT, plus per-doc token, byte, and char counts."""
    eot = eot_id(tok)
    ids = [e.ids for e in tok.encode_batch_fast(texts)]
    tokens = to_tokens(list(chain.from_iterable(x + [eot] for x in ids)))
    lengths = np.array([len(x) + 1 for x in ids], dtype=np.int64)
    n_bytes = np.array([len(t.encode()) for t in texts], dtype=np.int64)
    n_chars = np.array([len(t) for t in texts], dtype=np.int64)
    return tokens, lengths, n_bytes, n_chars


_worker_tok: Tokenizer | None = None


def _init_worker(tokenizer_path: str) -> None:
    global _worker_tok
    os.environ["TOKENIZERS_PARALLELISM"] = "false"  # parallelism comes from processes
    _worker_tok = load_tokenizer(tokenizer_path)


def _encode_row_group(shard: str, row_group: int, download: bool) -> Docs:
    assert _worker_tok is not None
    return encode_docs(_worker_tok, corpus.read_texts(shard, row_group, download))


class Writer:
    """Splits a stream of encoded row groups into val (whole docs first) and train."""

    def __init__(self, out_dir: Path, train_tokens: int, val_tokens: int):
        self.out_dir, self.train_target, self.val_target = out_dir, train_tokens, val_tokens
        self.train_file = open(out_dir / "train.bin.tmp", "wb")
        self.val_parts: list[np.ndarray] = []
        self.train = {"tokens": 0, "docs": 0}
        self.val = {"tokens": 0, "docs": 0, "bytes": 0, "chars": 0}

    @property
    def done(self) -> bool:
        return self.train["tokens"] >= self.train_target

    def add(self, docs: Docs) -> None:
        tokens, lengths, n_bytes, n_chars = docs
        ends = np.cumsum(lengths)
        k = 0  # docs going to val
        if self.val["tokens"] < self.val_target:
            need = self.val_target - self.val["tokens"]
            k = min(int(np.searchsorted(ends, need)) + 1, len(lengths))
            self.val_parts.append(tokens[: ends[k - 1]])
            self.val["tokens"] += int(ends[k - 1])
            self.val["docs"] += k
            self.val["bytes"] += int(n_bytes[:k].sum())
            self.val["chars"] += int(n_chars[:k].sum())
        offset = int(ends[k - 1]) if k else 0
        take = tokens[offset : offset + self.train_target - self.train["tokens"]]
        self.train_file.write(take.tobytes())
        self.train["tokens"] += len(take)
        doc_starts = ends[k:] - lengths[k:] - offset
        self.train["docs"] += int((doc_starts < len(take)).sum())

    def finish(self, meta: dict) -> dict:
        self.train_file.close()
        if not self.done or self.val["tokens"] < self.val_target:
            raise RuntimeError(f"corpus ran out: train {self.train}, val {self.val}")
        np.concatenate(self.val_parts).tofile(self.out_dir / "val.bin.tmp")
        for split in ("train", "val"):
            os.replace(self.out_dir / f"{split}.bin.tmp", self.out_dir / f"{split}.bin")
        meta = {**meta, "dtype": "uint16", "train": self.train, "val": self.val}
        (self.out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        return meta


def build_fineweb(args: argparse.Namespace, out_dir: Path, base: dict) -> dict:
    writer = Writer(out_dir, args.train_tokens, args.val_tokens)
    tasks = ((shard, rg, args.download) for shard, rg in corpus.row_groups(corpus.DATA_SHARDS))
    results = corpus.map_ordered(
        _encode_row_group, tasks, args.processes, _init_worker, (str(args.tokenizer),)
    )
    t0 = last_log = time.perf_counter()
    n_row_groups = 0
    with closing(results):
        for docs in results:
            writer.add(docs)
            n_row_groups += 1
            if time.perf_counter() - last_log > 10 or writer.done:
                last_log = time.perf_counter()
                done = writer.train["tokens"] + writer.val["tokens"]
                print(
                    f"{n_row_groups} row groups, {done / 1e6:,.1f}M tokens, "
                    f"{done / (last_log - t0) / 1e6:.2f}M tokens/s",
                    flush=True,
                )
            if writer.done:
                break
    seconds = time.perf_counter() - t0
    return writer.finish(
        {
            **base,
            "source": f"{corpus.REPO} sample-10BT",
            "revision": corpus.REVISION,
            "row_groups": n_row_groups,
            "build": {"seconds": round(seconds, 1), "processes": args.processes},
        }
    )


# Smoke data: sentences from a tiny random grammar. Offline and learnable, so a smoke training
# run's loss falls well below ln(vocab) within a few hundred steps.
_WORDS = {
    "det": "the a every one this that".split(),
    "adj": "small red quiet old bright heavy curious green happy tired".split(),
    "noun": "cat robot river teacher garden engine bird student lamp city".split(),
    "verb": "sees follows builds carries finds moves paints answers".split(),
    "prep": "near under behind beside above".split(),
}


def _sentence(rng: random.Random) -> str:
    def w(kind: str) -> str:
        return rng.choice(_WORDS[kind])

    s = f"{w('det')} {w('adj')} {w('noun')} {w('verb')} {w('det')} {w('noun')}"
    if rng.random() < 0.5:
        s += f" {w('prep')} {w('det')} {w('adj')} {w('noun')}"
    return s.capitalize() + "."


def build_smoke(args: argparse.Namespace, out_dir: Path, base: dict) -> dict:
    rng = random.Random(0)
    tok = load_tokenizer(args.tokenizer)
    writer = Writer(out_dir, args.train_tokens, args.val_tokens)
    while not writer.done:
        texts = [" ".join(_sentence(rng) for _ in range(rng.randint(3, 12))) for _ in range(1000)]
        writer.add(encode_docs(tok, texts))
    return writer.finish({**base, "source": "synthetic grammar (prepare_data.py --smoke)"})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--smoke", action="store_true", help="build the offline smoke dataset")
    p.add_argument("--name", help="output folder under datasets/ (default from token budget)")
    p.add_argument("--train-tokens", type=int, help="exact train size (default 20M; smoke 1M)")
    p.add_argument("--val-tokens", type=int, help="min val size, whole docs (default 2M; 100k)")
    p.add_argument("--tokenizer", type=Path, default=TOKENIZER_PATH)
    p.add_argument("--processes", type=int, default=os.cpu_count() or 1)
    p.add_argument("--download", action="store_true", help="download whole shards first")
    args = p.parse_args()
    if args.smoke:
        args.train_tokens = args.train_tokens or 1_000_000
        args.val_tokens = args.val_tokens or 100_000
        args.name = args.name or "smoke"
    else:
        args.train_tokens = args.train_tokens or 20_000_000
        args.val_tokens = args.val_tokens or 2_000_000
        args.name = args.name or f"fineweb-edu-{args.train_tokens / 1e6:g}M"

    out_dir = ROOT / "datasets" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "meta.json").unlink(missing_ok=True)
    tok = load_tokenizer(args.tokenizer)
    base = {
        "tokenizer_sha256": tokenizer_hash(args.tokenizer),
        "vocab_size": tok.get_vocab_size(),
        "eot_id": eot_id(tok),
    }
    meta = (build_smoke if args.smoke else build_fineweb)(args, out_dir, base)
    val = meta["val"]
    print(
        f"wrote {out_dir}: {meta['train']['tokens']:,} train / {val['tokens']:,} val tokens; "
        f"val {val['bytes'] / val['tokens']:.3f} bytes/token, "
        f"{val['chars'] / val['tokens']:.3f} chars/token"
    )


if __name__ == "__main__":
    main()
