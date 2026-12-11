"""Collect evaluation results into tables and plots for the report.

Reads results/padaccheda/metrics_*_<split>.json, the matching prediction
files and the training histories, and writes:

  results/padaccheda/comparison_<split>.csv   one row per system
  results/padaccheda/by_length_<split>.csv    member F1 by source length
  results/padaccheda/seeds_<split>.csv        mean/spread over seeds, plus paired
                                              Phase I - random difference per seed
  results/plots/padaccheda_comparison.png     member F1 / exact match per system
  results/plots/padaccheda_by_length.png      member F1 by source length
  results/plots/padaccheda_training.png       validation member F1 during training
"""
import argparse
import csv
import json
import re
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.padaccheda.metrics import Tally  # noqa: E402

LENGTH_BUCKETS = [(0, 25), (26, 50), (51, 100), (101, 10_000)]
BASE_SEED = 13                       # the seed of the unsuffixed runs
SEED_SUFFIX = re.compile(r"_s(\d+)$")  # extra-seed runs are named <system>_s<seed>


def load_metrics(results: Path, split: str) -> dict[str, dict]:
    return {p.stem[len("metrics_"):-len(split) - 1]: json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(results.glob(f"metrics_*_{split}.json"))}


def by_length(pred_path: Path) -> dict[str, dict]:
    tallies = {f"{lo}-{hi}" if hi < 10_000 else f">{lo - 1}": Tally() for lo, hi in LENGTH_BUCKETS}
    with pred_path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            n = len(r["source"])
            label = next(k for (lo, hi), k in zip(LENGTH_BUCKETS, tallies) if lo <= n <= hi)
            tallies[label].add(r["target"], r["prediction"])
    return {k: t.scores() for k, t in tallies.items()}


def seed_rows(metrics: dict[str, dict]) -> list[dict]:
    """Member F1 over seeds for every system that has extra-seed runs, plus
    the paired Phase I - random difference for each seed."""
    by_system: dict[str, dict[int, float]] = {}
    for name, m in metrics.items():
        base = SEED_SUFFIX.sub("", name)
        seed = int(match.group(1)) if (match := SEED_SUFFIX.search(name)) else BASE_SEED
        by_system.setdefault(base, {})[seed] = m["all"]["members"]["f1"]
    rows = []
    for system, scores in sorted(by_system.items()):
        if len(scores) > 1:
            values = list(scores.values())
            rows.append({"system": system, "seeds": len(values), "member_f1_mean": round(statistics.mean(values), 4),
                         "member_f1_std": round(statistics.stdev(values), 4),
                         "member_f1_min": min(values), "member_f1_max": max(values)})
    pairs = {sys: scores for sys, scores in by_system.items() if len(scores) > 1}
    random_name = next((s for s in pairs if "random" in s), None)
    phase1_name = random_name and random_name.replace("random", "phase1")
    if phase1_name in pairs:
        diffs = [pairs[phase1_name][seed] - pairs[random_name][seed]
                 for seed in sorted(set(pairs[random_name]) & set(pairs[phase1_name]))]
        rows.append({"system": f"{phase1_name} - {random_name} (paired by seed)", "seeds": len(diffs),
                     "member_f1_mean": round(statistics.mean(diffs), 4),
                     "member_f1_std": round(statistics.stdev(diffs), 4) if len(diffs) > 1 else 0.0,
                     "member_f1_min": round(min(diffs), 4), "member_f1_max": round(max(diffs), 4)})
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description="Build Padaccheda comparison tables and plots")
    ap.add_argument("--results", default="results/padaccheda")
    ap.add_argument("--metrics-dir", default="results/metrics")
    ap.add_argument("--plots", default="results/plots")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    results, plots = Path(args.results), Path(args.plots)
    plots.mkdir(parents=True, exist_ok=True)

    all_metrics = load_metrics(results, args.split)
    metrics = {k: v for k, v in all_metrics.items() if not SEED_SUFFIX.search(k)}
    seeds = seed_rows(all_metrics)
    if seeds:
        write_csv(results / f"seeds_{args.split}.csv", seeds)
    rows = [{"system": name, "lines": m["all"]["lines"],
             "exact_match": m["all"]["exact_match"], "char_error_rate": m["all"]["char_error_rate"],
             "word_precision": m["all"]["words"]["precision"], "word_recall": m["all"]["words"]["recall"],
             "word_f1": m["all"]["words"]["f1"], "member_f1": m["all"]["members"]["f1"],
             "changed_member_f1": m["changed"]["members"]["f1"], "ms_per_line": m["ms_per_line"]}
            for name, m in metrics.items()]
    write_csv(results / f"comparison_{args.split}.csv", rows)

    lengths = {name: by_length(results / f"predictions_{name}_{args.split}.jsonl") for name in metrics}
    length_rows = [{"system": name, "length": bucket, "lines": s["lines"], "member_f1": s["members"]["f1"],
                    "exact_match": s["exact_match"]}
                   for name, buckets in lengths.items() for bucket, s in buckets.items()]
    write_csv(results / f"by_length_{args.split}.csv", length_rows)

    names = [r["system"] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4))
    x = range(len(names))
    ax.bar([i - 0.2 for i in x], [r["member_f1"] for r in rows], 0.4, label="member F1")
    ax.bar([i + 0.2 for i in x], [r["exact_match"] for r in rows], 0.4, label="exact match")
    ax.set_xticks(list(x), names, rotation=20, ha="right")
    ax.set_ylim(0, 1)
    ax.set_title(f"Segmentation on DCS {args.split} ({rows[0]['lines']} lines)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots / "padaccheda_comparison.png", dpi=150)

    fig, ax = plt.subplots(figsize=(8, 4))
    for name, buckets in lengths.items():
        ax.plot(list(buckets), [s["members"]["f1"] for s in buckets.values()], marker="o", label=name)
    ax.set_xlabel("source length (characters)")
    ax.set_ylabel("member F1")
    ax.set_title("Accuracy by input length")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plots / "padaccheda_by_length.png", dpi=150)

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    for path in sorted(Path(args.metrics_dir).glob("padaccheda_lstm_*_history.json")):
        if SEED_SUFFIX.search(path.stem.removesuffix("_history")):
            continue
        hist = json.loads(path.read_text(encoding="utf-8"))["history"]
        left.plot([h["epoch"] for h in hist], [h["val_member_f1"] for h in hist],
                  label=path.stem.replace("padaccheda_", "").replace("_history", ""))
    left.set(xlabel="epoch", ylabel="validation member F1", title="LSTM splitters")
    left.legend(fontsize=8)
    byt5 = Path(args.metrics_dir) / "padaccheda_byt5_history.json"
    if byt5.exists():
        hist = json.loads(byt5.read_text(encoding="utf-8"))["history"]
        right.plot([h["step"] for h in hist], [h["val_member_f1"] for h in hist], marker="o")
    right.set(xlabel="optimiser step", ylabel="validation member F1", title="ByT5-small")
    fig.tight_layout()
    fig.savefig(plots / "padaccheda_training.png", dpi=150)

    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
