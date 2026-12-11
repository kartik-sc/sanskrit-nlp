"""Evaluate a splitter on a frozen split sample.

Systems:
  identity : returns the input unchanged (whitespace baseline)
  lstm     : an LSTM checkpoint from train_lstm.py
  byt5     : a ByT5 directory from train_byt5.py

Scores are reported for all lines and separately for "changed" lines, where
the gold output differs from the input. Predictions are saved next to the
metrics so errors can be inspected.
"""
import argparse
import time
from pathlib import Path

from src.padaccheda.metrics import Tally
from src.padaccheda.pipeline import load_system
from src.padaccheda.utils import read_jsonl, write_json, write_jsonl


def main():
    ap = argparse.ArgumentParser(description="Evaluate a Padaccheda splitter")
    ap.add_argument("--system", required=True, choices=["identity", "lstm", "byt5"])
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--name", required=True, help="run name used in output file names")
    ap.add_argument("--data-dir", default="data/padaccheda")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--limit", type=int, default=5_000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out-dir", default="results/padaccheda")
    args = ap.parse_args()

    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = read_jsonl(data_dir / f"{args.split}.jsonl", args.limit)
    predict = load_system(args.system, args.checkpoint, data_dir, args.batch_size)

    start = time.time()
    preds = predict([r["source"] for r in records])
    seconds = time.time() - start

    overall, changed = Tally(), Tally()
    for r, p in zip(records, preds):
        overall.add(r["target"], p)
        if r["source"] != r["target"]:
            changed.add(r["target"], p)

    write_jsonl(out_dir / f"predictions_{args.name}_{args.split}.jsonl",
                ({"id": r["id"], "work": r["work"], "source": r["source"],
                  "target": r["target"], "prediction": p} for r, p in zip(records, preds)))
    metrics = {"system": args.system, "checkpoint": args.checkpoint, "split": args.split,
               "all": overall.scores(), "changed": changed.scores(),
               "seconds": round(seconds, 1), "ms_per_line": round(1000 * seconds / len(records), 2)}
    write_json(out_dir / f"metrics_{args.name}_{args.split}.json", metrics)
    print(metrics)


if __name__ == "__main__":
    main()
