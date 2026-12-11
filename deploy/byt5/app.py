"""Vercel entrypoint for ByT5 alone: the fine-tuned model as torch-free int8 NumPy.

A separate project from the LSTM API (deploy/api): ByT5 widens to 1.2 GB of
float32 and takes seconds per verse on one vCPU, so it gets its own function
and can never slow down or crowd out the LSTMs.

The model loads on the first /split, not at start-up, so /health answers at
once; a warm instance keeps it for later requests. /stats reports the load
time and peak memory of this instance. deploy/stage.py copies code and weights here.
"""
import os
import time
from collections.abc import Callable
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("PADACCHEDA_ORIGINS", "https://vakya-nu.vercel.app,http://localhost:3000,http://127.0.0.1:3000")
os.environ.setdefault("PADACCHEDA_MAX_TEXT", "600")      # about two verses, ~30 s on one vCPU
os.environ.setdefault("PADACCHEDA_QUEUE_SECONDS", "20")  # then 503 rather than a pile-up
os.environ.setdefault("PADACCHEDA_RATE_LIMIT", "6")      # per visitor per minute: ~8 s of CPU each

from src.padaccheda.api import create_app  # noqa: E402  (reads the settings above)
from src.padaccheda.byt5_numpy import load  # noqa: E402

WEIGHTS = HERE / "models" / "byt5_int8"
stats: dict[str, float] = {}


def lazy_byt5() -> Callable[[list[str]], list[str]]:
    """A splitter that loads the weights on its first call. The API calls
    splitters under its lock, so the model is loaded once."""
    model = None

    def split(sources: list[str]) -> list[str]:
        nonlocal model
        if model is None:
            start = time.perf_counter()
            model = load(WEIGHTS)
            stats["load_seconds"] = round(time.perf_counter() - start, 2)
        return model(sources)

    return split


app = create_app(lambda: ({"byt5": lazy_byt5()}, None))


@app.get("/stats")
def usage() -> dict[str, float | bool]:
    import resource  # Linux only, like the Vercel runtime

    return {**stats, "loaded": "load_seconds" in stats,
            "peak_memory_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024}
