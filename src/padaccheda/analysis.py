"""Error analysis and example cases for the three demo models.

    python -m src.padaccheda.analysis

Reads the test predictions written by evaluate.py (DVC-tracked, so run
`dvc pull` first) and writes a small committed summary,
results/padaccheda/analysis_test.json, that the web export can use without
the predictions.

Every wrong line falls into exactly one class:

- hyphen_vs_space: right letters and right boundaries, but a compound
  boundary and a word boundary are swapped ("-" vs " ");
- boundary: right letters, boundaries elsewhere wrong (missed or extra split);
- letters: the letters differ, i.e. a sound at a junction was restored wrongly
  (or the model changed something it should have copied).
"""
import argparse
from pathlib import Path

from src.padaccheda.metrics import normalize
from src.padaccheda.utils import read_jsonl, write_json

MODELS = {"byt5": "byt5", "lstm-phase1": "lstm_phase1_50k", "lstm-random": "lstm_random_50k"}
ERROR_CLASSES = ("hyphen_vs_space", "boundary", "letters")
# Examples are drawn from lines of readable length, in file order (files are pre-shuffled).
EXAMPLE_CHARS = (25, 80)
EXAMPLES_PER_CASE = 3


def error_class(gold: str, pred: str) -> str | None:
    gold, pred = normalize(gold), normalize(pred)
    if gold == pred:
        return None
    if gold.replace("-", " ") == pred.replace("-", " "):
        return "hyphen_vs_space"
    if gold.replace("-", "").replace(" ", "") == pred.replace("-", "").replace(" ", ""):
        return "boundary"
    return "letters"


def error_breakdown(records: list[dict]) -> dict:
    counts = dict.fromkeys(ERROR_CLASSES, 0)
    for r in records:
        if cls := error_class(r["target"], r["prediction"]):
            counts[cls] += 1
    return {"lines": len(records), "errors": sum(counts.values()), **counts}


def case_of(correct: dict[str, bool]) -> str | None:
    if all(correct.values()):
        return "all_correct"
    if not any(correct.values()):
        return "all_wrong"
    if correct["byt5"] and not correct["lstm-phase1"] and not correct["lstm-random"]:
        return "only_byt5"
    if correct["lstm-phase1"] and not correct["lstm-random"]:
        return "phase1_helps"
    return None


def examples(predictions: dict[str, list[dict]]) -> list[dict]:
    """Lines every model saw, grouped by which models got them right."""
    by_id = {m: {r["id"]: r for r in recs} for m, recs in predictions.items()}
    picked: dict[str, list[dict]] = {}
    lo, hi = EXAMPLE_CHARS
    for r in predictions["byt5"]:
        if not lo <= len(r["source"]) <= hi or any(r["id"] not in by_id[m] for m in MODELS):
            continue
        preds = {m: by_id[m][r["id"]]["prediction"] for m in MODELS}
        case = case_of({m: normalize(p) == normalize(r["target"]) for m, p in preds.items()})
        if case and len(picked.setdefault(case, [])) < EXAMPLES_PER_CASE:
            picked[case].append({"id": r["id"], "work": r["work"], "source": r["source"],
                                 "target": r["target"], "predictions": preds, "case": case})
    return [ex for case in ("all_correct", "only_byt5", "phase1_helps", "all_wrong") for ex in picked.get(case, [])]


def main():
    ap = argparse.ArgumentParser(description="Error classes and example cases on the test set")
    ap.add_argument("--results", default="results/padaccheda")
    args = ap.parse_args()

    results = Path(args.results)
    predictions = {m: read_jsonl(results / f"predictions_{name}_test.jsonl") for m, name in MODELS.items()}
    write_json(results / "analysis_test.json", {
        "error_classes": {m: error_breakdown(recs) for m, recs in predictions.items()},
        "examples": examples(predictions),
    })


if __name__ == "__main__":
    main()
