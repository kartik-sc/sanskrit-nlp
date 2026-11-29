"""Compare two word-length measures on the cleaned corpus.

Measures: code points (len(word)) vs aksharas (approximate syllable units).
Nothing here decides a winner. It produces evidence on several criteria so
you can argue it yourself:

 1. Resolution   : how many distinct values / how much entropy each measure has.
 2. Agreement    : Pearson + Spearman between the two, and the mean gap.
 3. Mark inflation: do Vedic accents / visarga / anusvara push code points
                   up without changing the akshara count?
 4. Brevity law  : do frequent words tend to be short (Zipf's law of
                   abbreviation)? Which measure shows it more clearly?
 5. Token vs type: length averaged over every occurrence (dominated by
                   frequent words) vs over unique words (dominated by rare ones).
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import regex

from src.segmentation.length_analysis import akshara_count

ACCENT = regex.compile(r"[\u0951-\u0954\u1cd0-\u1cff]")
MARK_ANY = regex.compile(r"\p{M}")


def entropy_bits(values):
    c = np.array(list(Counter(values).values()), dtype=float)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def build_table(path):
    freq = Counter()
    with open(path, encoding="utf-8") as f:
        for line in f:
            freq.update(line.split())
    rows = [{"word": w, "freq": n, "codepoints": len(w), "aksharas": akshara_count(w),
             "has_accent": bool(ACCENT.search(w)), "n_marks": len(MARK_ANY.findall(w))}
            for w, n in freq.items()]
    df = pd.DataFrame(rows)
    df["log10_freq"] = np.log10(df["freq"])
    return df


def spearman(a, b):
    return float(a.rank().corr(b.rank()))


def main():
    ap = argparse.ArgumentParser(description="Compare word-length measures")
    ap.add_argument("--words", default="data/processed/clean_corpus_v2.txt")
    ap.add_argument("--tables", default="results/tables")
    ap.add_argument("--plots", default="results/plots")
    ap.add_argument("--metrics", default="results/metrics/word_length_comparison.json")
    ap.add_argument("--prefix", default="working_1m")
    args = ap.parse_args()
    for d in (args.tables, args.plots, Path(args.metrics).parent):
        Path(d).mkdir(parents=True, exist_ok=True)

    df = build_table(args.words)
    w = df["freq"]
    out = {"types": int(len(df)), "tokens": int(w.sum())}

    # 1 resolution
    for m in ("codepoints", "aksharas"):
        tok = np.repeat(df[m].values, w.values)
        out[m] = {
            "distinct_values_types": int(df[m].nunique()),
            "entropy_bits_types": entropy_bits(df[m]),
            "mean_type": float(df[m].mean()), "median_type": float(df[m].median()),
            "std_type": float(df[m].std()),
            "cv_type": float(df[m].std() / df[m].mean()),
            "mean_token": float(tok.mean()), "median_token": float(np.median(tok)),
            "std_token": float(tok.std()),
        }

    # 2 agreement
    out["agreement"] = {
        "pearson_types": float(df["codepoints"].corr(df["aksharas"])),
        "spearman_types": spearman(df["codepoints"], df["aksharas"]),
        "mean_codepoints_per_akshara_types": float(df["codepoints"].sum() / df["aksharas"].sum()),
        "mean_gap_codepoints_minus_aksharas": float((df["codepoints"] - df["aksharas"]).mean()),
    }

    # 3 mark inflation
    gap = df["codepoints"] - df["aksharas"]
    acc = df["has_accent"]
    out["mark_inflation"] = {
        "accented_types": int(acc.sum()),
        "mean_gap_accented": float(gap[acc].mean()) if acc.any() else None,
        "mean_gap_unaccented": float(gap[~acc].mean()),
        "gap_vs_n_marks_pearson": float(gap.corr(df["n_marks"])),
    }

    # 4 brevity law (type level, and frequency-weighted via log freq)
    out["brevity_law"] = {
        "spearman_codepoints_vs_log_freq": spearman(df["codepoints"], df["log10_freq"]),
        "spearman_aksharas_vs_log_freq": spearman(df["aksharas"], df["log10_freq"]),
        "note": "negative = frequent words are shorter. Computed over types with freq>=1; "
                "hapax-heavy tails can dominate, so also see the freq>=5 row.",
    }
    big = df[df["freq"] >= 5]
    out["brevity_law"]["types_freq_ge_5"] = int(len(big))
    out["brevity_law"]["spearman_codepoints_vs_log_freq_ge5"] = spearman(big["codepoints"], big["log10_freq"])
    out["brevity_law"]["spearman_aksharas_vs_log_freq_ge5"] = spearman(big["aksharas"], big["log10_freq"])

    Path(args.metrics).write_text(json.dumps(out, indent=2), encoding="utf-8")

    # tables
    t, p = Path(args.tables), args.prefix
    for m in ("codepoints", "aksharas"):
        g = df.groupby(m).agg(types=("word", "count"), tokens=("freq", "sum"),
                              mean_log10_freq=("log10_freq", "mean")).reset_index()
        g.to_csv(t / f"{p}_length_profile_{m}.csv", index=False)
    pd.crosstab(df["codepoints"], df["aksharas"]).to_csv(t / f"{p}_codepoints_by_aksharas_types.csv")
    df.sort_values("freq", ascending=False).head(50).to_csv(t / f"{p}_top50_with_lengths.csv", index=False)

    # plots
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pl = Path(args.plots)

    fig, ax = plt.subplots(figsize=(6, 5))
    cx, ay = df["codepoints"].clip(upper=40), df["aksharas"].clip(upper=25)
    h = ax.hist2d(cx, ay, bins=[np.arange(0.5, 41.5), np.arange(0.5, 26.5)], cmap="viridis",
                  norm=matplotlib.colors.LogNorm())
    fig.colorbar(h[3], label="number of word types (log)")
    ax.set_xlabel("code points"); ax.set_ylabel("aksharas")
    ax.set_title("Code points vs aksharas (types)")
    fig.tight_layout(); fig.savefig(pl / f"{p}_codepoints_vs_aksharas.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, m, cap in zip(axes, ("codepoints", "aksharas"), (30, 20)):
        g = df.groupby(m)["log10_freq"].mean()
        g = g[g.index <= cap]
        ax.plot(g.index, g.values, marker="o")
        ax.set_xlabel(m); ax.set_ylabel("mean log10(frequency)")
        ax.set_title(f"Brevity law check: {m}")
    fig.tight_layout(); fig.savefig(pl / f"{p}_brevity_law.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=False)
    for ax, m, cap in zip(axes, ("codepoints", "aksharas"), (30, 20)):
        bins = np.arange(0.5, cap + 1.5)
        ax.hist(df[m].clip(upper=cap), bins=bins, density=True, alpha=0.6, label="types")
        ax.hist(np.repeat(df[m].clip(upper=cap).values, w.values), bins=bins,
                density=True, alpha=0.6, label="tokens")
        ax.set_title(f"{m}: types vs tokens"); ax.set_xlabel(m); ax.legend()
    fig.tight_layout(); fig.savefig(pl / f"{p}_types_vs_tokens.png", dpi=150); plt.close(fig)

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
