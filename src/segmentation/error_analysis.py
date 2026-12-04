"""Segmentation error analysis.

1. Automatic red-flag counts over ALL sentences (cheap heuristics).
2. A seeded random sample written to CSV with an empty `label` column for
   MANUAL annotation. Suggested labels: ok / over_split / under_split / noise.
   Report precision of boundaries from your hand labels, not from the flags.
"""
import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

import regex

from src.segmentation.length_analysis import words_of, whitespace_count
from src.segmentation.segment_sentences import ends_with_terminator

LATIN = regex.compile(r"\p{Script=Latin}")
DIGIT = regex.compile(r"\p{N}")
# "।। १० ।।" / "॥ १.२ ॥" : a verse number between two danda runs is ONE terminator
VERSE_TAIL = regex.compile(r"[।॥]+\s*\p{Nd}+(?:[.\-–]\p{Nd}+)*\s*[।॥]+")
DANDA_RUN = regex.compile(r"[।॥]+")


def flags(sentence):
    n = whitespace_count(sentence)
    f = []
    if n <= 2:
        f.append("very_short")
    if n > 100:
        f.append("very_long")
    if not ends_with_terminator(sentence):
        f.append("no_terminator")
    if LATIN.search(sentence):
        f.append("has_latin")
    if DIGIT.search(sentence):
        f.append("has_digits")
    if regex.match(r"^[\p{P}\s]", sentence):
        f.append("starts_with_punct")
    if regex.match(r"^\p{Nd}+\s", sentence):
        f.append("starts_with_number")
    # count danda RUNS after collapsing "danda + verse number + danda" into one
    if len(DANDA_RUN.findall(VERSE_TAIL.sub("॥", sentence))) > 1:
        f.append("multiple_dandas_inside")
    return f


def main():
    ap = argparse.ArgumentParser(description="Segmentation error analysis")
    ap.add_argument("--sentences", default="data/processed/sentences.txt")
    ap.add_argument("--sample-size", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sample-out", default="results/tables/segmentation_sample_for_labeling.csv")
    ap.add_argument("--metrics", default="results/metrics/segmentation_error_flags.json")
    args = ap.parse_args()

    counts, total, flagged_examples = Counter(), 0, {}
    lines = []
    with open(args.sentences, encoding="utf-8") as f:
        for i, line in enumerate(f):
            s = line.rstrip("\n")
            lines.append(s)
            total += 1
            for fl in flags(s):
                counts[fl] += 1
                ex = flagged_examples.setdefault(fl, [])
                if len(ex) < 5:
                    ex.append({"line": i + 1, "tokens": whitespace_count(s),
                               "truncated": len(s) > 200, "text": s[:200]})

    random.seed(args.seed)
    idx = sorted(random.sample(range(total), min(args.sample_size, total)))
    Path(args.sample_out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.sample_out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["line_no", "sentence", "auto_flags", "label", "note"])
        for i in idx:
            w.writerow([i + 1, lines[i], ";".join(flags(lines[i])), "", ""])

    out = {"total_sentences": total,
           "flag_counts": dict(counts),
           "flag_rates": {k: v / total for k, v in counts.items()},
           "examples": flagged_examples}
    Path(args.metrics).write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                  encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("total_sentences", "flag_counts")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
