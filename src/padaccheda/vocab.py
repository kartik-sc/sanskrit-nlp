"""Character vocabulary shared by the LSTM splitter and the Phase I language model.

Sharing one vocabulary is what lets the language model's embedding and
encoder weights be copied into the splitter.
"""
import json
from collections import Counter
from pathlib import Path
from typing import Iterable


class CharVocab:
    PAD, BOS, EOS, UNK = 0, 1, 2, 3
    SPECIALS = ["<pad>", "<s>", "</s>", "<unk>"]

    def __init__(self, chars: list[str]):
        self.itos = self.SPECIALS + chars
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.itos)

    @classmethod
    def build(cls, texts: Iterable[str], min_count: int = 5) -> "CharVocab":
        """Characters seen at least `min_count` times, most frequent first."""
        counts = Counter(ch for text in texts for ch in text)
        return cls([c for c, n in counts.most_common() if n >= min_count])

    def encode(self, text: str, bos: bool = False, eos: bool = False) -> list[int]:
        ids = [self.stoi.get(c, self.UNK) for c in text]
        return [self.BOS] * bos + ids + [self.EOS] * eos

    def decode(self, ids: Iterable[int]) -> str:
        out = []
        for i in ids:
            if i == self.EOS:
                break
            if i >= len(self.SPECIALS):
                out.append(self.itos[i])
        return "".join(out)

    def save(self, path: Path) -> None:
        chars = self.itos[len(self.SPECIALS):]
        Path(path).write_text(json.dumps(chars, ensure_ascii=False, indent=0), encoding="utf-8", newline="\n")

    @classmethod
    def load(cls, path: Path) -> "CharVocab":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))
