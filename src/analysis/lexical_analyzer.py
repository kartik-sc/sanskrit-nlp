"""
Lexical Analysis Module for Sanskrit NLP.

Performs:
- Type-token analysis and Type-Token Ratio (TTR)
- Frequency distributions and rank tables
- Vocabulary coverage at 10%, 25%, 50%, 75%, 90%, 95%, and 99%
- Zipf's law regression (slope, intercept, R^2)
- Comparative analysis across Raw, Cleaned V1, and Cleaned V2 corpora
"""

import argparse  # Built-in library to read command-line flags (e.g., --raw, --v1) when running the script
import json  # Built-in library to save our final numeric results into a .json file
from collections import Counter  # Fast dictionary-like tool that automatically counts how many times each word appears
from pathlib import Path  # Modern, OS-independent way to handle file and folder paths (works on Windows & Linux)
from typing import Any, Dict, List, Tuple  # Type hints so readers/editors know what data types functions expect and return

import matplotlib.pyplot as plt  # Plotting library used to draw and save our PNG graphs
import numpy as np  # Fast numerical library used for cumulative sums, logarithms, and line fitting
import pandas as pd  # Data table library used to build clean tables and export them as .csv files

# Configure Devanagari-compatible font if available
# Set the font priority list so Matplotlib uses "Nirmala UI" (Windows Devanagari font) instead of showing blank boxes for Sanskrit words
plt.rcParams["font.sans-serif"] = ["Nirmala UI", "DejaVu Sans", "Arial Unicode MS", "sans-serif"]
# Tell Matplotlib to use a standard hyphen '-' for negative numbers on axes (avoids missing-glyph warnings)
plt.rcParams["axes.unicode_minus"] = False

# The 7 vocabulary coverage milestones required by Phase 1 (10%, 25%, 50%, 75%, 90%, 95%, and 99% of running tokens)
COVERAGE_THRESHOLDS = [0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]


def compute_type_token_stats(counter: Counter) -> Dict[str, Any]:
    """Calculate core type-token statistics, TTR, and hapax legomena."""
    # Total tokens (N): add up the counts of every word in the corpus (total running words)
    total_tokens = sum(counter.values())
    # Total types (V): count how many unique/distinct words exist in the Counter dictionary
    total_types = len(counter)
    # Type-Token Ratio (TTR = V / N): measures vocabulary richness; guard against dividing by 0 if file is empty
    ttr = (total_types / total_tokens) if total_tokens > 0 else 0.0

    # Hapax legomena (frequency == 1) & Dis legomena (frequency == 2)
    # Count how many unique words appeared ONLY 1 time in the entire corpus
    hapax_count = sum(1 for freq in counter.values() if freq == 1)
    # Count how many unique words appeared ONLY 2 times in the entire corpus
    dis_count = sum(1 for freq in counter.values() if freq == 2)

    # What percentage of all UNIQUE words (types) are hapax words?
    hapax_type_pct = (hapax_count / total_types * 100) if total_types > 0 else 0.0
    # What percentage of all RUNNING words (tokens) are hapax words?
    hapax_token_pct = (hapax_count / total_tokens * 100) if total_tokens > 0 else 0.0

    # Return all computed numbers inside a clean Python dictionary
    return {
        "tokens": total_tokens,
        "types": total_types,
        "type_token_ratio": ttr,
        "ttr_percentage": round(ttr * 100, 2),  # Convert TTR (e.g. 0.4958) to percentage (49.58)
        "hapax_legomena": hapax_count,
        "hapax_type_percentage": round(hapax_type_pct, 2),
        "hapax_token_percentage": round(hapax_token_pct, 2),
        "dis_legomena": dis_count,
    }


def compute_coverage(
    sorted_freqs: List[int],  # Word frequencies sorted from most frequent to least frequent
    total_tokens: int,  # Total running words (N)
    total_types: int,  # Total unique words (V)
    thresholds: List[float] = COVERAGE_THRESHOLDS,  # Target fractions like [0.10, 0.25, ...]
) -> Dict[str, Dict[str, Any]]:
    """
    Calculate the number of types required to cover specified cumulative
    token percentages (e.g. 10%, 25%, 50%, 75%, 90%, 95%, 99%).
    """
    # If the corpus is empty, return 0s for every threshold so the program does not crash
    if total_tokens == 0 or not sorted_freqs:
        return {
            f"{int(t * 100)}%": {
                "target_coverage": t,
                "types_required": 0,
                "type_percentage": 0.0,
                "tokens_accumulated": 0,
                "actual_coverage": 0.0,
            }
            for t in thresholds
        }

    # Build a running sum array: [f1, f1+f2, f1+f2+f3, ..., total_tokens]
    cum_tokens = np.cumsum(sorted_freqs)
    # Empty dictionary to store results for each threshold (10%, 25%, etc.)
    coverage_results = {}

    # Loop through each target percentage (0.10, 0.25, ..., 0.99)
    for t in thresholds:
        # Calculate exact number of tokens we need to reach (e.g., 50% of 803,139 = 401,569.5)
        target_tokens = t * total_tokens
        # Find first index where cumulative tokens >= target_tokens
        # np.searchsorted uses fast binary search on the sorted cum_tokens array to find that cutoff position
        idx = int(np.searchsorted(cum_tokens, target_tokens))
        # Safety check: if floating-point rounding pushes idx past the end, clamp it to the last valid index
        if idx >= len(sorted_freqs):
            idx = len(sorted_freqs) - 1

        # Since Python list indexes start at 0, index 0 means 1 word type, index 24 means 25 word types
        types_needed = idx + 1
        # Actual total tokens covered by taking the top `types_needed` words
        actual_tokens = int(cum_tokens[idx])
        # Actual fraction of corpus covered (may be slightly above target, e.g. 0.500003 instead of 0.50)
        actual_cov = actual_tokens / total_tokens
        # Percentage of the entire vocabulary needed to reach this coverage
        type_pct = (types_needed / total_types) * 100

        # Save all metrics for this threshold under a readable key like "50%"
        coverage_results[f"{int(round(t * 100))}%"] = {
            "target_coverage": t,
            "types_required": types_needed,
            "type_percentage": round(type_pct, 4),
            "tokens_accumulated": actual_tokens,
            "actual_coverage": round(actual_cov, 6),
        }

    return coverage_results


def compute_zipf_parameters(sorted_freqs: List[int]) -> Dict[str, Any]:
    """
    Fit log10(frequency) = log10(C) - s * log10(rank) to estimate
    Zipf exponent s and fit quality R^2.
    """
    # Need at least 2 data points to fit a straight line; otherwise return 0s
    if len(sorted_freqs) < 2:
        return {"slope": 0.0, "intercept": 0.0, "r_squared": 0.0, "alpha": 0.0}

    # Create rank numbers [1, 2, 3, ..., V] corresponding to each sorted frequency
    ranks = np.arange(1, len(sorted_freqs) + 1)
    # Take base-10 logarithm of ranks (x-axis of Zipf plot)
    log_ranks = np.log10(ranks)
    # Take base-10 logarithm of frequencies (y-axis of Zipf plot)
    log_freqs = np.log10(sorted_freqs)

    # Linear regression: log(f) = a * log(r) + b, where a = -s
    # np.polyfit(..., deg=1) fits the best straight line through the (log_ranks, log_freqs) points
    slope, intercept = np.polyfit(log_ranks, log_freqs, deg=1)
    # Compute the frequency values predicted by our fitted straight line
    predicted = slope * log_ranks + intercept

    # Residual sum of squares: how far the real data points are from our fitted line
    ss_res = np.sum((log_freqs - predicted) ** 2)
    # Total sum of squares: total spread/variance of the real log frequencies
    ss_tot = np.sum((log_freqs - np.mean(log_freqs)) ** 2)
    # R-squared (goodness of fit, 0 to 1): closer to 1 means the data closely follows a straight line in log-log space
    r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    # Return slope, positive Zipf exponent s (-slope), y-intercept, and R^2
    return {
        "slope": round(float(slope), 4),
        "zipf_exponent_s": round(float(-slope), 4),
        "intercept": round(float(intercept), 4),
        "r_squared": round(float(r_squared), 4),
    }


def analyze_text_corpus(
    file_path: Path,  # Path to the .txt corpus file
    name: str,  # Label for this corpus ("Raw", "Cleaned V1", or "Cleaned V2")
    top_n: int = 500,  # How many top frequent words to store in the report/CSV
    thresholds: List[float] = COVERAGE_THRESHOLDS,  # Coverage targets to evaluate
) -> Dict[str, Any]:
    """
    Stream and analyze a plain text corpus file.
    Tokens are whitespace-delimited per shared project contract.
    """
    # Create an empty Counter to hold {word: frequency}
    counter = Counter()

    # Open the corpus file in UTF-8 encoding and read it one line at a time (memory efficient)
    with file_path.open("r", encoding="utf-8") as f:
        for line in f:
            # Split the line on whitespace (spaces/tabs/newlines) per project baseline tokenization contract
            tokens = line.split()
            # If the line is not empty, add all its tokens to the Counter
            if tokens:
                counter.update(tokens)

    # Compute N, V, TTR, hapax, and dis legomena
    stats = compute_type_token_stats(counter)
    total_tokens = stats["tokens"]
    total_types = stats["types"]

    # Sort descending by frequency; secondary alphabetical sort for deterministic ordering
    # -item[1] sorts highest frequency first; item[0] breaks frequency ties alphabetically so rank order never changes randomly
    sorted_items = sorted(counter.items(), key=lambda item: (-item[1], item[0]))
    # Extract just the numbers [f1, f2, f3, ...] in ranked order
    sorted_freqs = [freq for _, freq in sorted_items]

    # Run vocabulary coverage analysis on the sorted frequencies
    coverage = compute_coverage(sorted_freqs, total_tokens, total_types, thresholds)
    # Run Zipf's law linear regression on the sorted frequencies
    zipf = compute_zipf_parameters(sorted_freqs)

    # Top N words
    # Build a list of dictionaries for the top 500 words with their rank, word string, count, and % share of corpus
    top_words = [
        {
            "rank": rank,
            "word": word,
            "frequency": freq,
            "percentage": round((freq / total_tokens * 100), 4) if total_tokens > 0 else 0.0,
        }
        for rank, (word, freq) in enumerate(sorted_items[:top_n], start=1)
    ]

    # Return everything for this corpus in one dictionary
    return {
        "name": name,
        "file_path": str(file_path),
        "summary": stats,
        "coverage": coverage,
        "zipf": zipf,
        "top_words": top_words,
        "_sorted_freqs": sorted_freqs,  # retained internally for plotting (removed before saving JSON)
    }


def generate_coverage_table(results: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """Generate comparative coverage DataFrame for CSV export."""
    rows = []
    # Create threshold labels ["10%", "25%", "50%", "75%", "90%", "95%", "99%"]
    threshold_keys = [f"{int(t * 100)}%" for t in COVERAGE_THRESHOLDS]

    # For each percentage threshold, collect types needed & % of vocab across Raw, V1, and V2 side by side
    for key in threshold_keys:
        row = {"Coverage Threshold": key}
        for name, res in results.items():
            cov = res["coverage"][key]
            row[f"{name} Types Needed"] = cov["types_required"]
            row[f"{name} % of Vocab"] = f"{cov['type_percentage']:.2f}%"
        rows.append(row)

    # Convert list of row dictionaries into a Pandas DataFrame table
    return pd.DataFrame(rows)


def generate_comparison_summary(results: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """Generate high-level comparative summary table."""
    rows = []
    # Build one summary row per corpus (Raw, Cleaned V1, Cleaned V2)
    for name, res in results.items():
        s = res["summary"]
        z = res["zipf"]
        c50 = res["coverage"]["50%"]
        c90 = res["coverage"]["90%"]
        rows.append({
            "Corpus": name,
            "Tokens": s["tokens"],
            "Types": s["types"],
            "TTR (%)": f"{s['ttr_percentage']:.2f}%",
            "Hapax Legomena (V1)": s["hapax_legomena"],
            "Hapax % of Types": f"{s['hapax_type_percentage']:.2f}%",
            "Types for 50% Coverage": c50["types_required"],
            "Types for 90% Coverage": c90["types_required"],
            "Zipf Exponent (s)": z["zipf_exponent_s"],
            "Zipf Fit (R^2)": z["r_squared"],
        })
    return pd.DataFrame(rows)


def plot_zipfs_law(results: Dict[str, Dict[str, Any]], output_path: Path) -> None:
    """Generate Zipf's law log-log plot comparing all corpora with reference line."""
    # Start a new blank figure, 10x7 inches, high resolution (300 DPI)
    plt.figure(figsize=(10, 7), dpi=300)

    # Assign distinct colors for the three corpus curves
    colors = {"Raw": "#e74c3c", "Cleaned V1": "#3498db", "Cleaned V2": "#2ecc71"}

    # Plot each corpus curve
    for name, res in results.items():
        freqs = res["_sorted_freqs"]
        ranks = np.arange(1, len(freqs) + 1)
        # Sample points logarithmically to reduce SVG/PNG density while keeping full curve fidelity
        # With ~400,000 points, pick 3,000 evenly spaced points on a log scale so plotting is fast and sharp
        if len(ranks) > 10000:
            indices = np.unique(np.round(np.geomspace(1, len(ranks), num=3000)).astype(int)) - 1
            sampled_ranks = ranks[indices]
            sampled_freqs = np.array(freqs)[indices]
        else:
            sampled_ranks = ranks
            sampled_freqs = freqs

        # Pull Zipf exponent (s) and R^2 to display directly in the legend
        s = res["zipf"]["zipf_exponent_s"]
        r2 = res["zipf"]["r_squared"]
        label = f"{name} (s = {s:.2f}, $R^2$ = {r2:.3f})"
        # Draw curve with both X and Y axes in logarithmic scale
        plt.loglog(
            sampled_ranks,
            sampled_freqs,
            label=label,
            color=colors.get(name, "black"),
            alpha=0.8,
            linewidth=1.8,
        )

    # Reference theoretical Zipf line s = 1.0 based on top frequency of Cleaned V2
    # Get rank-1 frequency of Cleaned V2 as the starting height for the ideal 1/r reference line
    max_f = results.get("Cleaned V2", list(results.values())[0])["_sorted_freqs"][0]
    ref_ranks = np.array([1, 100_000])
    # Ideal Zipf rule: f(r) = max_f / r (slope = -1 in log-log space)
    ref_freqs = max_f / ref_ranks
    plt.loglog(
        ref_ranks,
        ref_freqs,
        label="Ideal Zipfian ($f \\propto 1/r$)",
        color="#34495e",
        linestyle="--",
        linewidth=1.5,
        alpha=0.7,
    )

    # Add plot title, axis labels, gridlines, legend, and clean margins
    plt.title("Zipf's Law Log-Log Rank vs. Frequency Distribution (Sanskrit Corpora)", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Log10 Rank ($r$)", fontsize=11)
    plt.ylabel("Log10 Frequency ($f$)", fontsize=11)
    plt.grid(True, which="both", linestyle=":", alpha=0.6)
    plt.legend(fontsize=10, loc="upper right", framealpha=0.95)
    plt.tight_layout()

    # Create output folder if missing, save PNG image, and close figure to free memory
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_vocabulary_coverage(results: Dict[str, Dict[str, Any]], output_path: Path) -> None:
    """Generate cumulative vocabulary coverage curves comparing all corpora."""
    # Start a new blank figure (10x7 inches, 300 DPI)
    plt.figure(figsize=(10, 7), dpi=300)

    colors = {"Raw": "#e74c3c", "Cleaned V1": "#3498db", "Cleaned V2": "#2ecc71"}

    # Plot cumulative coverage curve for each corpus
    for name, res in results.items():
        freqs = res["_sorted_freqs"]
        total_tokens = res["summary"]["tokens"]
        # Running total of tokens covered as we include more ranked word types
        cum_tokens = np.cumsum(freqs)
        # Convert running token count into percentage of total corpus (0% to 100%)
        cum_coverage_pct = (cum_tokens / total_tokens) * 100
        ranks = np.arange(1, len(freqs) + 1)

        # Sample for plotting efficiency
        # Pick 3,000 log-spaced points when vocabulary > 10,000 so the curve draws cleanly without 400k redundant points
        if len(ranks) > 10000:
            indices = np.unique(np.round(np.geomspace(1, len(ranks), num=3000)).astype(int)) - 1
            sampled_ranks = ranks[indices]
            sampled_cov = cum_coverage_pct[indices]
        else:
            sampled_ranks = ranks
            sampled_cov = cum_coverage_pct

        # Plot rank vs cumulative coverage %
        plt.plot(
            sampled_ranks,
            sampled_cov,
            label=f"{name} (Tokens: {total_tokens:,})",
            color=colors.get(name, "black"),
            linewidth=2.0,
        )

    # Highlight key thresholds: 50%, 75%, 90%, 95%
    # Draw horizontal dashed guide lines so readers can immediately see where curves cross 50%, 75%, 90%, 95%
    for thresh in [50, 75, 90, 95]:
        plt.axhline(y=thresh, color="gray", linestyle="--", alpha=0.4, linewidth=0.8)
        plt.text(10, thresh + 0.8, f"{thresh}% coverage", color="#555", fontsize=8)

    # Use log scale on the X-axis because vocabulary rank spans from 1 to ~436,000
    plt.xscale("log")
    plt.title("Cumulative Vocabulary Coverage Curve (Sanskrit Corpora)", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Vocabulary Types (Rank in log scale)", fontsize=11)
    plt.ylabel("Cumulative Token Coverage (%)", fontsize=11)
    plt.ylim(0, 102)
    plt.grid(True, which="both", linestyle=":", alpha=0.6)
    plt.legend(fontsize=10, loc="lower right", framealpha=0.95)
    plt.tight_layout()

    # Save figure as PNG and free memory
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_top_words_comparison(results: Dict[str, Dict[str, Any]], output_path: Path, top_k: int = 15) -> None:
    """Generate bar chart comparing top words across V1 and V2."""
    # Map top 15 words -> frequencies for Cleaned V1 and Cleaned V2
    v1_words = {item["word"]: item["frequency"] for item in results["Cleaned V1"]["top_words"][:top_k]}
    v2_words = {item["word"]: item["frequency"] for item in results["Cleaned V2"]["top_words"][:top_k]}

    # Union of top words
    # Use V2's top 15 words as the X-axis order
    words = list(dict.fromkeys(list(v2_words.keys())[:top_k]))
    # Look up each word's frequency in V1 and V2
    v1_freqs = [v1_words.get(w, 0) for w in words]
    v2_freqs = [v2_words.get(w, 0) for w in words]

    # X positions [0, 1, ..., 14] and bar width so V1 and V2 bars sit side by side
    x = np.arange(len(words))
    width = 0.38

    plt.figure(figsize=(12, 6), dpi=300)
    # Draw V1 bars shifted slightly left, V2 bars shifted slightly right
    plt.bar(x - width / 2, v1_freqs, width, label="Cleaned V1", color="#3498db")
    plt.bar(x + width / 2, v2_freqs, width, label="Cleaned V2", color="#2ecc71")

    plt.xlabel("Word Types", fontsize=11)
    plt.ylabel("Frequency", fontsize=11)
    plt.title(f"Top {top_k} Words Comparison: Cleaned V1 vs. Cleaned V2", fontsize=13, fontweight="bold", pad=12)
    # Place Devanagari words on the X-axis rotated 45 degrees so they don't overlap
    plt.xticks(x, words, rotation=45, ha="right", fontsize=10)
    plt.grid(axis="y", linestyle=":", alpha=0.6)
    plt.legend(fontsize=10)
    plt.tight_layout()

    # Save chart to PNG and close figure
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()


def main():
    # Create a command-line argument parser so users can override default input/output file paths via terminal flags
    parser = argparse.ArgumentParser(description="Run Lexical Analysis on Sanskrit Corpora")
    parser.add_argument("--raw", default="data/interim/working_1m.txt", help="Path to raw corpus text")
    parser.add_argument("--v1", default="data/processed/clean_corpus.txt", help="Path to Cleaned V1 corpus text")
    parser.add_argument("--v2", default="data/processed/clean_corpus_v2.txt", help="Path to Cleaned V2 corpus text")
    parser.add_argument("--metrics-out", default="results/metrics/lexical_analysis.json", help="Output path for metrics JSON")
    parser.add_argument("--tables-dir", default="results/tables", help="Directory for CSV tables")
    parser.add_argument("--plots-dir", default="results/plots", help="Directory for PNG plots")
    # Parse the flags passed in the terminal (or use the defaults above if none were passed)
    args = parser.parse_args()

    # Pair each display label with its Path object
    corpora_specs = [
        ("Raw", Path(args.raw)),
        ("Cleaned V1", Path(args.v1)),
        ("Cleaned V2", Path(args.v2)),
    ]

    # Dictionary to hold analysis results for all 3 corpora
    results = {}
    for name, path in corpora_specs:
        # Stop immediately with a clear error if any corpus file is missing
        if not path.exists():
            raise FileNotFoundError(f"Corpus file not found: {path}")
        print(f"Analyzing {name} corpus ({path})...", flush=True)
        # Analyze this corpus and store its dictionary of results
        results[name] = analyze_text_corpus(path, name=name)

    # Ensure output directories for tables and plots exist
    tables_dir = Path(args.tables_dir)
    plots_dir = Path(args.plots_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. Save Summary CSV & Coverage CSV
    summary_df = generate_comparison_summary(results)
    summary_csv_path = tables_dir / "corpus_comparison.csv"
    summary_df.to_csv(summary_csv_path, index=False, encoding="utf-8")
    print(f"Saved summary comparison table to {summary_csv_path}")

    coverage_df = generate_coverage_table(results)
    coverage_csv_path = tables_dir / "vocabulary_coverage.csv"
    coverage_df.to_csv(coverage_csv_path, index=False, encoding="utf-8")
    print(f"Saved vocabulary coverage table to {coverage_csv_path}")

    # 2. Save individual top frequency tables
    # For each corpus, export its top 500 ranked words as a separate CSV
    for name, res in results.items():
        slug = name.lower().replace(" ", "_")  # e.g. "Cleaned V2" -> "cleaned_v2"
        top_df = pd.DataFrame(res["top_words"][:500])
        csv_path = tables_dir / f"frequency_top500_{slug}.csv"
        top_df.to_csv(csv_path, index=False, encoding="utf-8")
        print(f"Saved top 500 frequencies for {name} to {csv_path}")

    # 3. Save comparative top 50 table
    # Compare how V2's top 50 words ranked and how often they appeared in V1 and Raw
    v2_top50 = results["Cleaned V2"]["top_words"][:50]
    top50_comparison_rows = []
    # Build quick lookup maps {word: (rank, frequency)} for V1 and Raw
    v1_map = {item["word"]: (item["rank"], item["frequency"]) for item in results["Cleaned V1"]["top_words"]}
    raw_map = {item["word"]: (item["rank"], item["frequency"]) for item in results["Raw"]["top_words"]}

    for item in v2_top50:
        w = item["word"]
        v2_rank, v2_f = item["rank"], item["frequency"]
        # Look up the same word in V1 and Raw; default to ("N/A", 0) if not in their top 500
        v1_rank, v1_f = v1_map.get(w, ("N/A", 0))
        raw_rank, raw_f = raw_map.get(w, ("N/A", 0))
        top50_comparison_rows.append({
            "V2 Rank": v2_rank,
            "Word": w,
            "V2 Frequency": v2_f,
            "V1 Rank": v1_rank,
            "V1 Frequency": v1_f,
            "Raw Rank": raw_rank,
            "Raw Frequency": raw_f,
        })
    top50_comp_df = pd.DataFrame(top50_comparison_rows)
    top50_comp_path = tables_dir / "top50_words_comparison.csv"
    top50_comp_df.to_csv(top50_comp_path, index=False, encoding="utf-8")
    print(f"Saved top 50 comparison table to {top50_comp_path}")

    # 4. Generate Visualizations
    # Save Zipf log-log plot, cumulative vocabulary coverage curve, and top-15 words bar chart
    zipf_plot_path = plots_dir / "zipfs_law.png"
    plot_zipfs_law(results, zipf_plot_path)
    print(f"Saved Zipf's Law plot to {zipf_plot_path}")

    cov_plot_path = plots_dir / "vocabulary_coverage.png"
    plot_vocabulary_coverage(results, cov_plot_path)
    print(f"Saved Vocabulary Coverage plot to {cov_plot_path}")

    top_plot_path = plots_dir / "top_words_comparison.png"
    plot_top_words_comparison(results, top_plot_path)
    print(f"Saved Top Words comparison plot to {top_plot_path}")

    # 5. Save JSON metrics (remove internal _sorted_freqs arrays to keep JSON clean and lightweight)
    json_metrics = {}
    for name, res in results.items():
        res_copy = dict(res)
        res_copy.pop("_sorted_freqs", None)
        json_metrics[name] = res_copy

    metrics_out_path = Path(args.metrics_out)
    metrics_out_path.parent.mkdir(parents=True, exist_ok=True)
    # ensure_ascii=False preserves actual Devanagari characters in JSON instead of \u0907 escape codes
    with metrics_out_path.open("w", encoding="utf-8") as f:
        json.dump(json_metrics, f, indent=2, ensure_ascii=False)
    print(f"Saved comprehensive metrics JSON to {metrics_out_path}")

    # Print the two summary tables directly in the terminal for quick inspection
    print("\n--- Summary Comparison Table ---")
    print(summary_df.to_string(index=False))
    print("\n--- Vocabulary Coverage Table ---")
    print(coverage_df.to_string(index=False))


# Standard Python entry point: only run main() when executed directly, not when imported by tests or other modules
if __name__ == "__main__":
    main()
