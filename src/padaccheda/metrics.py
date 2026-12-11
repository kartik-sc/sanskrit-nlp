"""Evaluation metrics for word segmentation.

Gold and predicted lines get the same normalisation (NFC, single spaces).
Words are compared at two levels:

* words   : split on spaces (sandhi resolution)
* members : split on spaces and hyphens (sandhi + compound splitting)

Word precision/recall/F1 are micro-averaged. Matches come from the longest
common subsequence of the two word lists, so a word only counts as correct
when it is in the right order relative to the other matched words.
"""
import re
from dataclasses import dataclass

from src.padaccheda.text import nfc

LEVELS = {"words": re.compile(r" "), "members": re.compile(r"[ -]")}


def normalize(line: str) -> str:
    return " ".join(nfc(line).split())


def lcs_length(a: list[str], b: list[str]) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


@dataclass
class Tally:
    """Running totals; add lines one at a time, read scores at the end."""
    lines: int = 0
    exact: int = 0
    char_edits: int = 0
    gold_chars: int = 0

    def __post_init__(self):
        self.counts = {level: [0, 0, 0] for level in LEVELS}  # matched, predicted, gold

    def add(self, gold: str, pred: str) -> None:
        gold, pred = normalize(gold), normalize(pred)
        self.lines += 1
        self.exact += gold == pred
        self.char_edits += edit_distance(pred, gold)
        self.gold_chars += len(gold)
        for level, sep in LEVELS.items():
            g, p = sep.split(gold), sep.split(pred)
            c = self.counts[level]
            c[0] += lcs_length(g, p)
            c[1] += len(p)
            c[2] += len(g)

    def scores(self) -> dict:
        out = {
            "lines": self.lines,
            "exact_match": _ratio(self.exact, self.lines),
            "char_error_rate": _ratio(self.char_edits, self.gold_chars),
        }
        for level, (matched, predicted, gold) in self.counts.items():
            p, r = _ratio(matched, predicted), _ratio(matched, gold)
            out[level] = {"precision": p, "recall": r,
                          "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0}
        return out


def _ratio(num: int, den: int) -> float:
    return round(num / den, 4) if den else 0.0
