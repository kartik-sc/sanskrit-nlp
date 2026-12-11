"""Stage the Vākya API for Vercel by copying code, lexicon and NumPy weights here.

    dvc pull                                   # lexicon and checkpoints
    python -m src.padaccheda.lstm_numpy models/padaccheda/lstm_phase1_50k.pt
    python -m src.padaccheda.lstm_numpy models/padaccheda/lstm_random_50k.pt
    python deploy/api/stage.py
    cd deploy/api && vercel deploy --prod

The lexicon and weights are DVC-tracked, not in git, so Vercel cannot build
the API from the repository: the CLI uploads this directory as staged. Only
the modules the API imports are copied; none of them imports torch.
"""
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

MODULES = ["__init__", "api", "pipeline", "lexicon", "metrics", "text", "sandhi", "vocab", "lstm_numpy"]
FILES = {
    "src/__init__.py": "src/__init__.py",
    **{f"src/padaccheda/{m}.py": f"src/padaccheda/{m}.py" for m in MODULES},
    "data/padaccheda/vocab.json": "data/vocab.json",
    "data/padaccheda/lexicon.sqlite": "data/lexicon.sqlite",
    "models/padaccheda/lstm_phase1_50k.npz": "models/lstm_phase1_50k.npz",
    "models/padaccheda/lstm_random_50k.npz": "models/lstm_random_50k.npz",
}


def main():
    missing = [src for src in FILES if not (ROOT / src).exists()]
    if missing:
        raise SystemExit("missing (see the steps at the top of this file):\n  " + "\n  ".join(missing))
    for folder in ("src", "data", "models"):
        shutil.rmtree(HERE / folder, ignore_errors=True)
    for src, dest in FILES.items():
        (HERE / dest).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / src, HERE / dest)
    size = sum(f.stat().st_size for f in HERE.rglob("*") if f.is_file()) / 1e6
    print(f"staged {len(FILES)} files in {HERE} ({size:.0f} MB before dependencies)")


if __name__ == "__main__":
    main()
