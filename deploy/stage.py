"""Stage a Vākya API deployment for Vercel: copy in the code, data and weights.

    dvc pull                                        # lexicon and checkpoints
    python -m src.padaccheda.lstm_numpy models/padaccheda/lstm_phase1_50k.pt
    python -m src.padaccheda.lstm_numpy models/padaccheda/lstm_random_50k.pt
    python -m src.padaccheda.byt5_numpy models/padaccheda/byt5
    python deploy/stage.py api                      # LSTMs + dictionary -> deploy/api
    python deploy/stage.py byt5                     # ByT5 alone         -> deploy/byt5
    cd deploy/<target> && vercel deploy

The lexicon and weights are DVC-tracked, not in git, so Vercel cannot build
either project from the repository: the CLI uploads the staged directory.
Only the modules the API imports are copied; none of them imports torch.
ByT5 is its own project because its weights and memory would not fit beside
the LSTMs, and its slow requests should never hold up theirs.
"""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMON = ["__init__", "api", "pipeline", "lexicon", "metrics", "text", "sandhi", "vocab"]
TARGETS = {
    "api": {
        "modules": COMMON + ["lstm_numpy"],
        "files": {
            "data/padaccheda/vocab.json": "data/vocab.json",
            "data/padaccheda/lexicon.sqlite": "data/lexicon.sqlite",
            "models/padaccheda/lstm_phase1_50k.npz": "models/lstm_phase1_50k.npz",
            "models/padaccheda/lstm_random_50k.npz": "models/lstm_random_50k.npz",
        },
    },
    "byt5": {
        "modules": COMMON + ["byt5_numpy"],
        "files": {"models/padaccheda/byt5_int8": "models/byt5_int8"},  # shards under 100 MB each
    },
}


def stage(target: str) -> None:
    here = ROOT / "deploy" / target
    spec = TARGETS[target]
    files = {
        "src/__init__.py": "src/__init__.py",
        **{f"src/padaccheda/{m}.py": f"src/padaccheda/{m}.py" for m in spec["modules"]},
        **spec["files"],
    }
    missing = [src for src in files if not (ROOT / src).exists()]
    if missing:
        raise SystemExit("missing (see the steps at the top of this file):\n  " + "\n  ".join(missing))
    for folder in ("src", "data", "models"):
        shutil.rmtree(here / folder, ignore_errors=True)
    for src, dest in files.items():
        (here / dest).parent.mkdir(parents=True, exist_ok=True)
        copy = shutil.copytree if (ROOT / src).is_dir() else shutil.copy2
        copy(ROOT / src, here / dest)
    size = sum(f.stat().st_size for f in here.rglob("*") if f.is_file() and ".vercel" not in f.parts) / 1e6
    print(f"staged {target} in {here} ({size:.0f} MB before dependencies)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("target", choices=TARGETS)
    stage(ap.parse_args().target)


if __name__ == "__main__":
    main()
