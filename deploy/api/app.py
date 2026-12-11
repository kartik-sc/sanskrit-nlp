"""Vercel entrypoint for the Vākya API: the NumPy LSTM splitters and the lexicon.

Vercel finds `app` here. Paths point into this directory as staged by
stage.py; every setting can still be overridden with a project env var.
ByT5 is left out: Vercel caps a Python function's own files at 225 MB, and
the int8 export alone is 304 MB.
"""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("PADACCHEDA_RUNTIME", "lite")
os.environ.setdefault("PADACCHEDA_ENABLED", "lstm-phase1,lstm-random")
os.environ.setdefault("PADACCHEDA_MODELS", str(HERE / "models"))
os.environ.setdefault("PADACCHEDA_DATA", str(HERE / "data"))
os.environ.setdefault("PADACCHEDA_ORIGINS", "https://vakya-nu.vercel.app,http://localhost:3000")

from src.padaccheda.api import app  # noqa: E402  (reads the settings above)

__all__ = ["app"]
