"""Collect committed results into the one JSON file the web app renders.

    python -m src.padaccheda.export_web

Reads only files that are in git (metrics JSON and the CSVs written by
report.py and analysis.py), so CI can regenerate it without DVC or PyTorch.
Nothing in the Research Lab is typed in by hand: change a result here, re-run
this, and the page follows. The shape is mirrored by web/src/lib/research.ts.
"""
import argparse
import csv
import json
import subprocess
from pathlib import Path

METRICS = Path("results/metrics")
RESULTS = Path("results/padaccheda")
OUT = Path("web/src/data/research.json")

# id used by the API and the web app -> run name in results/
RUNS = {"byt5": "byt5", "lstm-phase1": "lstm_phase1_50k", "lstm-random": "lstm_random_50k"}
SYSTEM_IDS = {"lstm_phase1_50k": "lstm-phase1", "lstm_random_50k": "lstm-random",
              "lstm_phase1_5k": "lstm-phase1-5k", "lstm_random_5k": "lstm-random-5k"}
TOP_WORDS = 40
RANK_POINTS = 500


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return [{k: _number(v) for k, v in row.items()} for row in csv.DictReader(f)]


def _number(value: str):
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            pass
    return value


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _system(name: str) -> str:
    if "paired" in name:
        return "phase1-gain"
    return SYSTEM_IDS.get(name, name)


def phase1() -> dict:
    profile = load(METRICS / "working_1m_profile.json")
    lexical = load(METRICS / "lexical_analysis.json")
    cleaned = lexical["Cleaned V2"]
    return {
        "documents": profile["documents"],
        "tokens": profile["total_tokens"],
        "types": profile["unique_types"],
        "sentences": load(METRICS / "segmentation.json")["sentences"],
        "character_distribution": {k: v["percentage"] for k, v in profile["character_distribution"].items()},
        "stages": [{"name": v["name"], **{k: v["summary"][k] for k in
                    ("tokens", "types", "type_token_ratio", "hapax_type_percentage")}}
                   for v in lexical.values()],
        "coverage": [{"coverage": c["target_coverage"], "types": c["types_required"],
                      "type_percentage": c["type_percentage"]} for c in cleaned["coverage"].values()],
        "top_words": [{"word": w["word"], "frequency": w["frequency"]} for w in cleaned["top_words"][:TOP_WORDS]],
        "rank_frequency": [[w["rank"], w["frequency"]] for w in cleaned["top_words"][:RANK_POINTS]],
        "cleaning": load(METRICS / "working_1m_cleaning_v2.json")["transformations"],
    }


def language_model() -> dict:
    data, history = load(METRICS / "padaccheda_lm_data.json"), load(METRICS / "padaccheda_lm_history.json")
    return {
        "train_lines": data["lm_train_lines"], "train_chars": data["lm_train_chars"],
        "vocab_size": data["vocab_size"], "leaks_removed": data["leak"],
        "best_val_bits_per_char": min(h["val_bits_per_char"] for h in history["history"]),
        "settings": {k: history["settings"][k] for k in ("emb_dim", "hidden", "window", "lr")},
        "history": [{"epoch": h["epoch"], "train_loss": round(h["train_loss"], 4),
                     "val_bits_per_char": h["val_bits_per_char"]} for h in history["history"]],
    }


SETTING_KEYS = ("train_size", "emb_dim", "hidden", "batch_size", "grad_accum", "lr", "epochs",
                "warmup_steps", "patience", "seed", "init_lm")


def model(model_id: str) -> dict:
    run = RUNS[model_id]
    h = load(METRICS / f"padaccheda_{run}_history.json")
    curve_keys = ("step", "epoch", "train_loss", "val_loss", "val_member_f1", "val_exact")
    seconds = h.get("seconds") or sum(e.get("train_seconds", 0) for e in h["history"])
    return {
        "id": model_id,
        "experiment": run,
        "parameters": h["parameters"],
        "train_pairs": h["train_pairs"],
        "train_minutes": round(seconds / 60, 1),
        "best_val_member_f1": h["best_val_member_f1"],
        "transferred": h.get("transferred", []),
        "settings": {k: v for k, v in h["settings"].items() if k in SETTING_KEYS},
        "history": [{k: e[k] for k in curve_keys if k in e} for e in h["history"]],
    }


def build() -> dict:
    dataset = load(METRICS / "padaccheda_dataset.json")
    return {
        "git_commit": git_commit(),
        "provenance": {
            "dcs_revision": dataset["dcs_revision"],
            "split_seed": dataset["settings"]["seed"],
            "excluded_time_slots": dataset["settings"]["exclude_time_slots"],
            "licences": {"dcs": "CC BY 4.0", "monier_williams": "CC BY-NC-SA 3.0"},
        },
        "dataset": {k: dataset[k] for k in ("filtering", "duplicates_removed", "splits", "phase1_exact_overlap")},
        "phase1": phase1(),
        "language_model": language_model(),
        "models": [model(m) for m in RUNS],
        "evaluation": {
            "comparison": [{**r, "system": _system(r["system"])} for r in rows(RESULTS / "comparison_test.csv")],
            "by_length": [{**r, "system": _system(r["system"])} for r in rows(RESULTS / "by_length_test.csv")],
            "seeds": [{**r, "system": _system(r["system"])} for r in rows(RESULTS / "seeds_test.csv")],
        },
        "errors": load(RESULTS / "analysis_test.json"),
        "lexicon": load(METRICS / "padaccheda_lexicon.json"),
        "retrieval": load(METRICS / "padaccheda_retrieval.json"),
    }


def main():
    ap = argparse.ArgumentParser(description="Write the web app's research.json")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(build(), f, ensure_ascii=False, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
