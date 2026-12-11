"""Padaccheda: neural Sanskrit word segmentation (Phase II)."""
import os

# Transformers v5 can download optimised kernels from the Hub when a model
# loads. Results must not depend on code fetched at run time (or on the
# network being up), so this is off unless explicitly enabled.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
