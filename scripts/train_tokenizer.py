"""Train the byte-level BPE tokenizer on a sample of FineWeb-Edu and write tokenizer.json.

The sample comes from the shard reserved for tokenizer training (see flattnres.corpus), so it is
disjoint from the train and val splits built by prepare_data.py.

    uv run scripts/train_tokenizer.py --sample-mb 300
"""

from __future__ import annotations

import argparse
import os
import time
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from flattnres import corpus
from flattnres.tokenizer import EOT, TOKENIZER_PATH, load_tokenizer, tokenizer_hash


def sample_texts(sample_bytes: int, processes: int, stats: dict) -> Iterator[str]:
    """Documents from the tokenizer shard, in order, until ``sample_bytes`` of UTF-8 text."""
    tasks = corpus.row_groups(corpus.TOKENIZER_SHARDS)
    with closing(corpus.map_ordered(corpus.read_texts, tasks, processes)) as results:
        for texts in results:
            for text in texts:
                stats["docs"] += 1
                stats["bytes"] += len(text.encode())
                yield text
                if stats["bytes"] >= sample_bytes:
                    return


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, default=TOKENIZER_PATH)
    p.add_argument("--sample-mb", type=float, default=300, help="MB of UTF-8 text to train on")
    p.add_argument("--vocab-size", type=int, default=8192)
    p.add_argument("--processes", type=int, default=min(os.cpu_count() or 1, 16))
    args = p.parse_args()

    tok = Tokenizer(models.BPE())
    # Every digit is its own token (helps arithmetic); ByteLevel then applies the GPT-2 split.
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Digits(individual_digits=True),
            pre_tokenizers.ByteLevel(add_prefix_space=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=2,
        special_tokens=[EOT],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )

    stats = {"docs": 0, "bytes": 0}
    t0 = time.perf_counter()
    texts = sample_texts(int(args.sample_mb * 1e6), args.processes, stats)
    tok.train_from_iterator(texts, trainer)
    elapsed = time.perf_counter() - t0
    tok.save(str(args.out))

    # Compression on a slice of the training sample; real numbers come from prepare_data's val.
    check = load_tokenizer(args.out)
    sample = list(sample_texts(2_000_000, args.processes, {"docs": 0, "bytes": 0}))
    n_tokens = sum(len(e.ids) for e in check.encode_batch(sample))
    n_bytes = sum(len(t.encode()) for t in sample)
    print(
        f"trained on {stats['docs']:,} docs / {stats['bytes'] / 1e6:.0f} MB in {elapsed:.0f}s; "
        f"vocab {check.get_vocab_size()}; {n_bytes / n_tokens:.2f} bytes/token on the first "
        f"{n_bytes / 1e6:.0f} MB; wrote {args.out} (sha256 {tokenizer_hash(args.out)})"
    )


if __name__ == "__main__":
    main()
