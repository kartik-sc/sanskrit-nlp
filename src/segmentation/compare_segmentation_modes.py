"""Run the segmenter under several settings and compare the outcome.

Use this to SEE what line handling and '.' splitting do to your corpus before
choosing a setting. Sentence length is in whitespace tokens (str.split()).
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.segmentation.segment_sentences import build_boundary, segment_document, ends_with_terminator
from src.segmentation.length_analysis import whitespace_count

CONFIGS = [
    ("keep_lines", "keep", False),
    ("join_lines", "join", False),
    ("keep_lines+period", "keep", True),
    ("join_lines+period", "join", True),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/processed/normalized_corpus.jsonl")
    ap.add_argument("--out", default="results/tables/segmentation_mode_comparison.csv")
    ap.add_argument("--max-docs", type=int, default=None)
    args = ap.parse_args()

    docs = []
    with open(args.input, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                docs.append(json.loads(line)["text"])
            if args.max_docs and len(docs) >= args.max_docs:
                break

    rows = []
    for name, mode, period in CONFIGS:
        b = build_boundary(period)
        lens, ends, n = [], 0, 0
        for text in docs:
            for s in segment_document(text, b, mode):
                n += 1
                lens.append(whitespace_count(s))
                if ends_with_terminator(s, period):
                    ends += 1
        a = np.array(lens)
        rows.append({"config": name, "sentences": n, "mean_tokens": round(float(a.mean()), 2),
                     "median_tokens": float(np.median(a)), "p95_tokens": float(np.percentile(a, 95)),
                     "max_tokens": int(a.max()),
                     "pct_len_le_2": round(float(100 * (a <= 2).mean()), 2),
                     "pct_len_gt_100": round(float(100 * (a > 100).mean()), 2),
                     "pct_ending_in_terminator": round(100 * ends / n, 2)})

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
