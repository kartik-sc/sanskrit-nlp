"""HTTP API behind the Vākya reader: word segmentation and dictionary lookup.

    uvicorn src.padaccheda.api:app --port 8000

Environment (defaults are the repo paths):
    PADACCHEDA_MODELS   directory with the checkpoints     (models/padaccheda)
    PADACCHEDA_DATA     directory with vocab and lexicon   (data/padaccheda)
    PADACCHEDA_RUNTIME  torch, or lite for the torch-free  (torch)
                        NumPy models used on Vercel
    PADACCHEDA_ENABLED  comma-separated model ids to load  (all the runtime has)
    PADACCHEDA_ORIGINS  comma-separated CORS origins       (localhost:3000 and
                                                            127.0.0.1:3000)
    PADACCHEDA_MAX_TEXT longest accepted text, characters  (2000)
    PADACCHEDA_QUEUE_SECONDS  how long a request waits for (60)
                        the model before a 503
    PADACCHEDA_RATE_LIMIT  /split and /compare calls allowed (0, no limit)
                        per client per minute before a 429

/split runs one model (by default the most accurate one loaded); /compare runs every
loaded model on the same text.
Inference is serialised with a lock: the models are not shared safely
between threads and one request at a time is enough for a reading tool.
A request that cannot get the lock in time is refused rather than queued
without bound, and the optional rate limit keeps one client from using up
a free hosting quota.
"""
import logging
import os
import threading
import time
from collections import deque
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from indic_transliteration import sanscript
from pydantic import BaseModel, Field

from src.padaccheda.lexicon import Lexicon
from src.padaccheda.pipeline import Padaccheda, Splitter, joined, load_system, normalize_input, split_words
from src.padaccheda.sandhi import SpanKind, align

# Model identifiers and the order used by the API and Next.js model selector.
ModelId = Literal["byt5", "lstm-phase1", "lstm-random"]
# Best validation member F1 first: ByT5 0.867, LSTM Phase I 0.824, LSTM random.
MODEL_ORDER: tuple[ModelId, ...] = ("byt5", "lstm-phase1", "lstm-random")
# Runtime -> model id -> (pipeline.load_system name, file under PADACCHEDA_MODELS).
RUNTIMES: dict[str, dict[str, tuple[str, str]]] = {
    "torch": {
        "byt5": ("byt5", "byt5"),
        "lstm-phase1": ("lstm", "lstm_phase1_50k.pt"),
        "lstm-random": ("lstm", "lstm_random_50k.pt"),
    },
    "lite": {
        "byt5": ("byt5-numpy", "byt5_int8"),
        "lstm-phase1": ("lstm-numpy", "lstm_phase1_50k.npz"),
        "lstm-random": ("lstm-numpy", "lstm_random_50k.npz"),
    },
}
MAX_TEXT = int(os.environ.get("PADACCHEDA_MAX_TEXT", "2000"))
QUEUE_SECONDS = float(os.environ.get("PADACCHEDA_QUEUE_SECONDS", "60"))
RATE_LIMIT = int(os.environ.get("PADACCHEDA_RATE_LIMIT", "0"))
LOCAL_ORIGINS = "http://localhost:3000,http://127.0.0.1:3000"
log = logging.getLogger(__name__)


def iast(text: str) -> str:
    """Transliterate the API response text to IAST for frontend display."""
    return sanscript.transliterate(text, sanscript.DEVANAGARI, sanscript.IAST)


# ------------------------------------------------------------------ schemas

class SplitRequest(BaseModel):
    """Request body for one-model segmentation."""
    text: str = Field(min_length=1, max_length=MAX_TEXT)
    model: ModelId | None = None     # None: Health.default_model


class CompareRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT)


class Word(BaseModel):
    text: str            # Devanagari; compound members joined by "-"
    iast: str


class AlignmentSpan(BaseModel):
    source: str
    target: str
    kind: SpanKind


class SplitResult(BaseModel):
    model: ModelId
    input: str           # the text as normalised before splitting
    output: str
    output_iast: str
    words: list[Word]
    alignment: list[AlignmentSpan]
    latency_ms: float


class CompareResult(BaseModel):
    input: str
    results: list[SplitResult]


class LemmaCandidate(BaseModel):
    lemma: str
    lemma_iast: str
    lemma_id: int | None
    dcs_frequency: int   # times DCS analyses this form as this lemma, not a contextual ranking
    grammar: str
    dcs_glosses: list[str]
    mw_definitions: list[str]


class LookupResult(BaseModel):
    word: str
    iast: str
    candidates: list[LemmaCandidate]


class Health(BaseModel):
    status: Literal["ok"]
    models: list[ModelId]
    default_model: ModelId | None
    lexicon: bool


# ------------------------------------------------------------------ rate limit

class RateLimiter:
    """Allow each client at most `limit` requests in any `window` seconds.

    Used as a FastAPI dependency. Counts live in this process, so on a
    serverless host each warm instance keeps its own: a cheap guard against
    one visitor draining the CPU quota, not an exact global limit.
    """

    def __init__(self, limit: int, window: float = 60.0):
        self.limit, self.window = limit, window
        self.hits: dict[str, deque[float]] = {}
        self.lock = threading.Lock()

    def __call__(self, request: Request) -> None:
        if self.limit <= 0:
            return
        now = time.monotonic()
        with self.lock:
            if len(self.hits) > 1000:  # forget clients that have gone quiet
                self.hits = {c: h for c, h in self.hits.items() if now - h[-1] < self.window}
            hits = self.hits.setdefault(client_address(request), deque())
            while hits and now - hits[0] >= self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                wait = max(1, round(self.window - (now - hits[0])))
                raise HTTPException(429, f"too many requests; try again in {wait} s",
                                    headers={"Retry-After": str(wait)})
            hits.append(now)


def client_address(request: Request) -> str:
    """The caller's IP: Vercel puts it first in x-forwarded-for."""
    forwarded = request.headers.get("x-forwarded-for", "")
    return forwarded.split(",")[0].strip() or (request.client.host if request.client else "unknown")


# ------------------------------------------------------------------ app

Loader = Callable[[], tuple[dict[str, Splitter], Lexicon | None]]


def load_from_env() -> tuple[dict[str, Splitter], Lexicon | None]:
    models = Path(os.environ.get("PADACCHEDA_MODELS", "models/padaccheda"))
    data = Path(os.environ.get("PADACCHEDA_DATA", "data/padaccheda"))
    available = RUNTIMES[os.environ.get("PADACCHEDA_RUNTIME", "torch")]
    enabled = os.environ.get("PADACCHEDA_ENABLED", ",".join(available)).split(",")
    splitters = {}
    for model_id in MODEL_ORDER:
        if model_id in enabled and model_id in available:
            system, checkpoint = available[model_id]
            splitters[model_id] = load_system(system, str(models / checkpoint), data, batch_size=16)
    lexicon_path = data / "lexicon.sqlite"
    return splitters, Lexicon(lexicon_path) if lexicon_path.exists() else None


def create_app(load: Loader = load_from_env) -> FastAPI:
    systems: dict[str, Padaccheda] = {}
    lexicons: list[Lexicon] = []
    lock = threading.Lock()
    limited = [Depends(RateLimiter(RATE_LIMIT))]

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        splitters, lexicon = load()
        systems.update({m: Padaccheda(s, lexicon) for m, s in splitters.items()})
        lexicons.extend([lexicon] if lexicon else [])
        yield
        systems.clear()
        lexicons.clear()

    app = FastAPI(title="Vākya API", summary="Padaccheda: Sanskrit word segmentation", lifespan=lifespan)
    origins = os.environ.get("PADACCHEDA_ORIGINS", LOCAL_ORIGINS).split(",")
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type"])

    def run(model: str | None, text: str) -> SplitResult:
        model = model or next((m for m in MODEL_ORDER if m in systems), None)
        system = systems.get(model)
        if system is None:
            raise HTTPException(503, f"model {model} is not loaded" if model else "no model is loaded")
        start = time.perf_counter()
        if not lock.acquire(timeout=QUEUE_SECONDS):
            raise HTTPException(503, "the server is busy with another request; try again in a moment")
        try:
            pieces = system.pieces(text)
        except Exception as error:
            log.exception("%s failed", model)
            raise HTTPException(500, f"{model} failed on this text ({type(error).__name__})") from error
        finally:
            lock.release()
        latency = (time.perf_counter() - start) * 1000
        source, output = normalize_input(text), joined(pieces)
        return SplitResult(
            model=model, input=source, output=output, output_iast=iast(output),
            words=[Word(text=w, iast=iast(w)) for w in split_words(pieces)],
            alignment=[AlignmentSpan(**vars(s)) for s in align(source, output)],
            latency_ms=round(latency, 1),
        )

    @app.get("/health")
    def health() -> Health:
        loaded = [m for m in MODEL_ORDER if m in systems]
        return Health(status="ok", models=loaded, default_model=loaded[0] if loaded else None,
                      lexicon=bool(lexicons))

    @app.post("/split", dependencies=limited)
    def split(req: SplitRequest) -> SplitResult:
        return run(req.model, req.text)

    @app.post("/compare", dependencies=limited)
    def compare(req: CompareRequest) -> CompareResult:
        results = [run(m, req.text) for m in MODEL_ORDER if m in systems]
        if not results:
            raise HTTPException(503, "no model is loaded")
        return CompareResult(input=results[0].input, results=results)

    @app.get("/lookup/{word}")
    def lookup(word: str) -> LookupResult:
        word = normalize_input(word)
        if not word or len(word) > 100:
            raise HTTPException(422, "word must be 1-100 characters")
        candidates = lexicons[0].lookup(word) if lexicons else []
        return LookupResult(word=word, iast=iast(word), candidates=[
            LemmaCandidate(lemma=c.lemma, lemma_iast=iast(c.lemma), lemma_id=c.lemma_id,
                           dcs_frequency=c.count, grammar=c.grammar, dcs_glosses=c.meanings,
                           mw_definitions=c.mw)
            for c in candidates
        ])

    return app


app = create_app()
