"""Vercel entrypoint for the Vākya API: the NumPy LSTM splitters and the lexicon.

Vercel finds `app` here. Paths point into this directory as staged by
deploy/stage.py; every setting can still be overridden with a project env var.
ByT5 is served by its own project (deploy/byt5): its weights and memory
would not fit beside the LSTMs, and its slow requests would hold theirs up.
"""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("PADACCHEDA_RUNTIME", "lite")
os.environ.setdefault("PADACCHEDA_ENABLED", "lstm-phase1,lstm-random")
os.environ.setdefault("PADACCHEDA_MODELS", str(HERE / "models"))
os.environ.setdefault("PADACCHEDA_DATA", str(HERE / "data"))
os.environ.setdefault("PADACCHEDA_ORIGINS", "https://vakya-nu.vercel.app,http://localhost:3000")
os.environ.setdefault("PADACCHEDA_RATE_LIMIT", "30")     # per visitor per minute; an LSTM split is ~0.1 s

from src.padaccheda.api import app  # noqa: E402  (reads the settings above)

__all__ = ["app"]
