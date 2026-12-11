"""Prepare the shared character vocabulary and the Phase I language-model text.

Vocabulary: characters of the DCS training split (sources and targets).

LM text: Phase I sentences (data/processed/sentences.txt) brought into the
splitter's input domain: NFC, avagraha attached, combining marks outside the
vocabulary (e.g. Vedic accents) deleted, every other unknown character
(dandas, digits, Latin, punctuation) turned into a space. Lines with Latin
letters are dropped, as are lines shorter than --min-chars.

Leakage guard: a Phase I line is removed when the line, or any of its
danda-separated parts, matches a DCS val/test source after dedup_key. DCS
lines are usually half-verses while Phase I sentences can be whole verses,
which is why the parts are checked too.
"""
import argparse
import random
import re
import unicodedata
from pathlib import Path

from src.padaccheda.text import attach_avagraha, dedup_key, nfc
from src.padaccheda.utils import read_jsonl, write_json
from src.padaccheda.vocab import CharVocab

_LATIN = re.compile(r"[A-Za-z]")
_DANDA = re.compile(r"[।॥]+")


def held_out_keys(data_dir: Path) -> set[str]:
    return {dedup_key(r["source"]) for s in ("val", "test")
            for r in read_jsonl(data_dir / f"{s}.jsonl")}


def leaks(line: str, keys: set[str]) -> bool:
    parts = [line] + _DANDA.split(line)
    return any((k := dedup_key(p)) and k in keys for p in parts)


def clean_for_lm(line: str, vocab: CharVocab) -> str:
    out = []
    for ch in attach_avagraha(nfc(line)):
        if ch in vocab.stoi:
            out.append(ch)
        elif not unicodedata.category(ch).startswith("M"):
            out.append(" ")
    return " ".join("".join(out).split())


def main():
    ap = argparse.ArgumentParser(description="Build vocab and Phase I LM text")
    ap.add_argument("--data-dir", default="data/padaccheda")
    ap.add_argument("--phase1", default="data/processed/sentences.txt")
    ap.add_argument("--min-count", type=int, default=5)
    ap.add_argument("--min-chars", type=int, default=10)
    ap.add_argument("--val-share", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--metrics", default="results/metrics/padaccheda_lm_data.json")
    args = ap.parse_args()
    data_dir = Path(args.data_dir)

    train = read_jsonl(data_dir / "train.jsonl")
    vocab = CharVocab.build((t for r in train for t in (r["source"], r["target"])), args.min_count)
    vocab.save(data_dir / "vocab.json")

    keys = held_out_keys(data_dir)
    stats = {"phase1_lines": 0, "latin": 0, "leak": 0, "short": 0}
    lines = []
    for raw in Path(args.phase1).read_text(encoding="utf-8").splitlines():
        stats["phase1_lines"] += 1
        if _LATIN.search(raw):
            stats["latin"] += 1
        elif leaks(raw, keys):
            stats["leak"] += 1
        elif len(line := clean_for_lm(raw, vocab)) < args.min_chars:
            stats["short"] += 1
        else:
            lines.append(line)

    random.Random(args.seed).shuffle(lines)
    n_val = int(len(lines) * args.val_share)
    for name, part in (("lm_val.txt", lines[:n_val]), ("lm_train.txt", lines[n_val:])):
        (data_dir / name).write_text("\n".join(part) + "\n", encoding="utf-8", newline="\n")

    stats.update(vocab_size=len(vocab), lm_train_lines=len(lines) - n_val, lm_val_lines=n_val,
                 lm_train_chars=sum(map(len, lines[n_val:])))
    write_json(Path(args.metrics), stats)
    print(stats)


if __name__ == "__main__":
    main()
