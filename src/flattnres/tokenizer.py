"""The repo's tokenizer: byte-level BPE, 8192 tokens, trained by ``scripts/train_tokenizer.py``.

``tokenizer.json`` at the repo root is the canonical copy. Documents are joined with a single
end-of-text token, which is appended by id; the literal string ``<|endoftext|>`` inside a document
is encoded as ordinary text.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from tokenizers import Tokenizer

TOKENIZER_PATH = Path(__file__).resolve().parents[2] / "tokenizer.json"
EOT = "<|endoftext|>"


def load_tokenizer(path: str | Path = TOKENIZER_PATH) -> Tokenizer:
    tok = Tokenizer.from_file(str(path))
    tok.encode_special_tokens = True  # document text can never produce EOT
    return tok


def eot_id(tok: Tokenizer) -> int:
    i = tok.token_to_id(EOT)
    if i is None:
        raise ValueError(f"tokenizer has no {EOT} token")
    return i


def tokenizer_hash(path: str | Path = TOKENIZER_PATH) -> str:
    """Short sha256 of the tokenizer file, stored in dataset metadata to catch mismatches."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]
