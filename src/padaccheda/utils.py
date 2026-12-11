"""Small helpers shared by the Padaccheda scripts."""
import json
import random
from pathlib import Path
from typing import Iterator

import numpy as np
import torch


def read_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    """The first `limit` records of a JSONL file (splits are pre-shuffled, so
    this is a random sample of the split)."""
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for _, line in zip(range(limit or 10**12), f)]


def write_jsonl(path: Path, records) -> None:
    with Path(path).open("w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_json(path: Path, data) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8", newline="\n")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def pad(seqs: list[list[int]], value: int = 0) -> torch.Tensor:
    width = max(map(len, seqs))
    return torch.tensor([s + [value] * (width - len(s)) for s in seqs])


def length_batches(lengths: list[int], batch_size: int, seed: int, pool: int = 50) -> Iterator[list[int]]:
    """Yield index batches of similar length, in random order.

    Indices are shuffled, cut into pools of `pool` batches, sorted by length
    inside each pool and then batched, which keeps padding low without
    making batch order predictable.
    """
    rng = random.Random(seed)
    order = list(range(len(lengths)))
    rng.shuffle(order)
    batches = []
    for start in range(0, len(order), batch_size * pool):
        chunk = sorted(order[start:start + batch_size * pool], key=lengths.__getitem__)
        batches += [chunk[i:i + batch_size] for i in range(0, len(chunk), batch_size)]
    rng.shuffle(batches)
    yield from batches
