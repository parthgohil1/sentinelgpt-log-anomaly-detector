"""Data loading, Tiny Shakespeare download, character tokenization, and batching."""

from __future__ import annotations

import os
import tempfile
import urllib.request
from pathlib import Path
from typing import Iterable

SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)
PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "input.txt"


def download_shakespeare(dest: Path = DEFAULT_DATA_PATH, force: bool = False) -> Path:
    """Download the Tiny Shakespeare dataset if it is not already present."""
    dest = Path(dest)
    if dest.exists() and not force and dest.stat().st_size > 1000:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        SHAKESPEARE_URL,
        headers={"User-Agent": "mini-gpt/1.0"},
    )
    with urllib.request.urlopen(req, timeout=30) as response:
        content = response.read()

    if len(content) < 1000:
        raise RuntimeError(
            f"Downloaded dataset is unexpectedly small ({len(content)} bytes)."
        )

    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=".input_", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as tmp_file:
            tmp_file.write(content)
        os.replace(tmp_name, dest)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise

    return dest


def load_text(data_path: str | Path | None = None, auto_download: bool = True) -> str:
    """Load training corpus text from disk, downloading Tiny Shakespeare by default."""
    path = Path(data_path) if data_path is not None else DEFAULT_DATA_PATH
    if not path.exists():
        if data_path is None and auto_download:
            print(f"Downloading Tiny Shakespeare dataset to {path} ...")
            download_shakespeare(path)
        else:
            raise FileNotFoundError(
                f"Dataset not found at '{path}'. "
                "Run 'python data_utils.py' to download Tiny Shakespeare or pass --data <file>."
            )
    return path.read_text(encoding="utf-8")


class CharTokenizer:
    """Simple character-level tokenizer mirroring Karpathy's GPT walkthrough.

    Optionally reserves a dedicated ``unk_token`` slot (used by the log anomaly
    detector so unseen attack characters map cleanly to a measurable token ID
    instead of raising or being silently dropped).
    """

    def __init__(self, chars: list[str], unk_token: str | None = None) -> None:
        if not chars:
            raise ValueError("Tokenizer vocabulary must contain at least one character.")
        self.chars = list(chars)
        self.unk_token = unk_token
        if unk_token is not None and unk_token not in self.chars:
            self.chars.append(unk_token)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}
        self.unk_id = self.stoi.get(unk_token) if unk_token is not None else None

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    @classmethod
    def from_text(cls, text: str, include_unk: bool = False, unk_token: str = "<UNK>") -> CharTokenizer:
        chars = sorted(set(text))
        return cls(chars, unk_token=unk_token if include_unk else None)

    @classmethod
    def from_dict(cls, data: dict) -> CharTokenizer:
        return cls(list(data["chars"]), unk_token=data.get("unk_token"))

    def to_dict(self) -> dict:
        payload: dict = {"chars": self.chars}
        if self.unk_token is not None:
            payload["unk_token"] = self.unk_token
        return payload

    def encode(self, text: str, skip_unknown: bool = False) -> list[int]:
        ids: list[int] = []
        for ch in text:
            idx = self.stoi.get(ch)
            if idx is None:
                if self.unk_id is not None:
                    ids.append(self.unk_id)
                    continue
                if skip_unknown:
                    continue
                raise ValueError(
                    f"Character {ch!r} is not in tokenizer vocabulary "
                    f"(size {self.vocab_size}). Pass --skip-unknown to ignore it."
                )
            ids.append(idx)
        return ids

    def encode_with_oov(self, text: str) -> tuple[list[int], list[bool]]:
        """Encode text while flagging out-of-vocabulary characters."""
        ids: list[int] = []
        oov_flags: list[bool] = []
        for ch in text:
            idx = self.stoi.get(ch)
            if idx is None:
                if self.unk_id is not None:
                    ids.append(self.unk_id)
                    oov_flags.append(True)
                    continue
                raise ValueError(
                    f"Character {ch!r} is not in tokenizer vocabulary "
                    f"(size {self.vocab_size})."
                )
            ids.append(idx)
            oov_flags.append(False)
        return ids, oov_flags

    def decode(self, indices: Iterable[int]) -> str:
        return "".join(self.itos[int(i)] for i in indices)


def encode_to_tensor(text: str, tokenizer: CharTokenizer):
    """Encode text to a 1D torch.long tensor."""
    import torch

    return torch.tensor(tokenizer.encode(text), dtype=torch.long)


def split_data(data, train_ratio: float = 0.9):
    """Split a 1D token tensor into training and validation splits."""
    if not (0.0 < train_ratio < 1.0):
        raise ValueError(f"train_ratio must be in (0, 1), got {train_ratio}.")
    n = int(train_ratio * len(data))
    if n <= 0 or n >= len(data):
        raise ValueError(
            f"Dataset of length {len(data)} is too small for train_ratio={train_ratio}."
        )
    return data[:n], data[n:]


def get_batch(data, block_size: int, batch_size: int, device: str):
    """Sample a random batch of (context, next-token target) pairs."""
    import torch

    if len(data) <= block_size:
        raise ValueError(
            f"Split length ({len(data)}) must be greater than block_size ({block_size})."
        )
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


def main() -> None:
    path = download_shakespeare()
    text = path.read_text(encoding="utf-8")
    tok = CharTokenizer.from_text(text)
    print(f"Dataset ready: {path}")
    print(f"Length: {len(text):,} characters | Vocab size: {tok.vocab_size}")
    print(f"Characters: {''.join(tok.chars)!r}")


if __name__ == "__main__":
    main()
