"""Word-length and sentence-length analysis with distribution graphs.

Word lengths   : from the cleaned lexical corpus (clean_corpus_v2.txt).
Sentence lengths: from sentences.txt (words per sentence).

Word length is measured two ways:
  * code points  - len(word) in Unicode characters (includes vowel signs etc.)
  * aksharas     - approximate orthographic syllables (a conjunct such as
                   क्ष or स्त counts as ONE unit), closer to how readers
                   perceive length.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import regex

AKSHARA = regex.compile(
    r"(?:[\u0915-\u0939\u0958-\u095f]\u094d)*"      # consonant + virama chain
    r"[\u0904-\u0939\u0950\u0958-\u0961]"          # base: vowel, consonant or OM
    r"[\u093a-\u094f\u0900-\u0903\u0951-\u0957\u0962\u0963"
    r"\u200c\u200d\u1cd0-\u1cff]*"                    # signs, accents, final virama
)
LETTER = regex.compile(r"[\p{Script=Devanagari}&&\p{L}]", flags=regex.V1)
EDGE_PUNCT = regex.compile(r"^\p{P}+|\p{P}+$")


def akshara_count(word):
    return len(AKSHARA.findall(word))


def words_of(sentence):
    """Whitespace tokens with edge punctuation stripped, letters required."""
    out = []
    for tok in sentence.split():
        tok = EDGE_PUNCT.sub("", tok)
        if tok and LETTER.search(tok):
            out.append(tok)
    return out


def whitespace_count(sentence):
    """Baseline project tokenisation: Python str.split(). Punctuation-only
    tokens such as '।' or '॥' and verse numbers COUNT as tokens here."""
    return len(sentence.split())


def summarize(values):
    a = np.asarray(values)
    if a.size == 0:
        return {}
    return {
        "count": int(a.size), "mean": float(a.mean()), "median": float(np.median(a)),
        "std": float(a.std()), "min": int(a.min()), "max": int(a.max()),
        "p5": float(np.percentile(a, 5)), "p25": float(np.percentile(a, 25)),
        "p75": float(np.percentile(a, 75)), "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "mode": int(Counter(values).most_common(1)[0][0]),
    }


def write_dist(path, values):
    c = Counter(values)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["length", "count", "proportion"])
        total = sum(c.values())
        for k in sorted(c):
            w.writerow([k, c[k], f"{c[k] / total:.6f}"])


def hist(values, title, xlabel, path, cap=None, logy=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    a = np.asarray(values)
    shown = a if cap is None else a[a <= cap]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = np.arange(0, (shown.max() if shown.size else 1) + 2) - 0.5
    ax.hist(shown, bins=bins, color="#3b6ea5", edgecolor="white")
    ax.axvline(a.mean(), color="crimson", ls="--", label=f"mean = {a.mean():.2f}")
    ax.axvline(np.median(a), color="black", ls=":", label=f"median = {np.median(a):.1f}")
    if logy:
        ax.set_yscale("log")
    note = f" (values > {cap} not shown: {int((a > cap).sum())})" if cap else ""
    ax.set_title(title + note)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("frequency" + (" (log)" if logy else ""))
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def loglog_counts(values, title, xlabel, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = Counter(values)
    xs = sorted(c)
    ys = [c[x] for x in xs]
    a = np.asarray(values)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.loglog(xs, ys, ".", markersize=4, color="#3b6ea5")
    ax.axvline(a.mean(), color="crimson", ls="--", label=f"mean = {a.mean():.2f}")
    ax.axvline(np.median(a), color="black", ls=":", label=f"median = {np.median(a):.1f}")
    ax.set_title(title)
    ax.set_xlabel(xlabel + " (log)")
    ax.set_ylabel("number of sentences (log)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Word/sentence length analysis")
    ap.add_argument("--words", default="data/processed/clean_corpus_v2.txt")
    ap.add_argument("--sentences", default="data/processed/sentences.txt")
    ap.add_argument("--tables", default="results/tables")
    ap.add_argument("--plots", default="results/plots")
    ap.add_argument("--metrics", default="results/metrics/length_analysis.json")
    ap.add_argument("--prefix", default="working_1m")
    args = ap.parse_args()

    for d in (args.tables, args.plots, Path(args.metrics).parent):
        Path(d).mkdir(parents=True, exist_ok=True)

    cp_len, ak_len = [], []
    with open(args.words, encoding="utf-8") as f:
        for line in f:
            for w in line.split():
                cp_len.append(len(w))
                ak_len.append(akshara_count(w))

    sent_len, sent_len_lex = [], []     # whitespace tokens (primary) / lexical words
    with open(args.sentences, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                sent_len.append(whitespace_count(line))
                sent_len_lex.append(len(words_of(line)))

    p, t = args.prefix, Path(args.tables)
    write_dist(t / f"{p}_word_length_codepoints.csv", cp_len)
    write_dist(t / f"{p}_word_length_aksharas.csv", ak_len)
    write_dist(t / f"{p}_sentence_length_words.csv", sent_len)
    write_dist(t / f"{p}_sentence_length_lexical.csv", sent_len_lex)

    pl = Path(args.plots)
    hist(cp_len, "Word length (Unicode code points)", "code points per word",
         pl / f"{p}_word_length_codepoints.png", cap=40)
    hist(ak_len, "Word length (aksharas)", "aksharas per word",
         pl / f"{p}_word_length_aksharas.png", cap=25)
    hist(sent_len, "Sentence length (whitespace tokens)", "whitespace tokens per sentence",
         pl / f"{p}_sentence_length_words.png", cap=150)
    loglog_counts(sent_len, "Sentence length distribution (log-log, full range)",
                  "whitespace tokens per sentence",
                  pl / f"{p}_sentence_length_words_log.png")

    metrics = {"word_length_codepoints": summarize(cp_len),
               "word_length_aksharas": summarize(ak_len),
               "sentence_length_whitespace_tokens": summarize(sent_len),
               "sentence_length_lexical_words": summarize(sent_len_lex)}
    Path(args.metrics).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
