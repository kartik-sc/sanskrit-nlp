"""Related-passage search with FastText embeddings trained on Phase I text.

    python -m src.padaccheda.retrieval build
    python -m src.padaccheda.retrieval search "धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः"
    python -m src.padaccheda.retrieval evaluate

FastText learns word vectors from the character n-grams of Phase I sentences
(training lines only), so inflected forms and compounds that share stems end
up near each other and unseen words still get a vector. A passage is the
IDF-weighted mean of its word vectors, length-normalised; search ranks by
cosine. The vectors need enough epochs on this small corpus (~0.7M tokens):
at 5 epochs held-out recall@1 was 0.12, at 30 it is 0.78.

This is *embedding-based similarity*: it finds passages that use similar
words, not passages proven to mean the same thing. `evaluate` therefore only
measures one concrete thing, whether a held-out passage can be found again
from half of its words, next to a plain TF-IDF word-overlap baseline.
"""
import argparse
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np
from gensim.models import FastText, KeyedVectors
from scipy import sparse

from src.padaccheda.utils import set_seed, write_json

TOP_K = (1, 5, 10)


def read_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def idf_weights(docs: list[list[str]]) -> dict[str, float]:
    df = Counter(w for doc in docs for w in set(doc))
    return {w: math.log((1 + len(docs)) / (1 + n)) + 1 for w, n in df.items()}


def unit_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-9)


def mean_vectors(wv: KeyedVectors, idf: dict[str, float], docs: list[list[str]]) -> np.ndarray:
    """IDF-weighted mean word vector per document. Words never seen when
    computing IDF get the rarest weight."""
    default = max(idf.values())
    out = np.zeros((len(docs), wv.vector_size), dtype=np.float32)
    for i, doc in enumerate(docs):
        if doc:
            weights = np.array([idf.get(w, default) for w in doc], dtype=np.float32)
            out[i] = (weights[:, None] * np.stack([wv[w] for w in doc])).sum(0) / weights.sum()
    return out


class EmbeddingIndex:
    def __init__(self, wv: KeyedVectors, docs: list[list[str]]):
        self.wv, self.idf = wv, idf_weights(docs)
        self.matrix = self.embed(docs)

    def embed(self, docs: list[list[str]]) -> np.ndarray:
        return unit_rows(mean_vectors(self.wv, self.idf, docs))

    def scores(self, docs: list[list[str]]) -> np.ndarray:
        return self.embed(docs) @ self.matrix.T


class TfidfIndex:
    """Sparse word-overlap baseline: cosine over IDF-weighted word counts."""

    def __init__(self, docs: list[list[str]]):
        self.idf = idf_weights(docs)
        self.vocab = {w: i for i, w in enumerate(self.idf)}
        self.matrix = self._vectorise(docs)

    def _vectorise(self, docs: list[list[str]]) -> sparse.csr_matrix:
        rows, cols, vals = [], [], []
        for r, doc in enumerate(docs):
            for w, n in Counter(w for w in doc if w in self.vocab).items():
                rows.append(r)
                cols.append(self.vocab[w])
                vals.append(n * self.idf[w])
        m = sparse.csr_matrix((vals, (rows, cols)), shape=(len(docs), len(self.vocab)), dtype=np.float32)
        norms = np.sqrt(m.multiply(m).sum(1)).A1
        return sparse.diags(1 / np.maximum(norms, 1e-9)) @ m

    def scores(self, docs: list[list[str]]) -> np.ndarray:
        return (self._vectorise(docs) @ self.matrix.T).toarray()


def rank_of(scores: np.ndarray, target: int) -> int:
    """1-based rank of `target` (ties count against it)."""
    return int((scores > scores[target]).sum()) + 1


def recall_report(ranks: list[int]) -> dict:
    return {**{f"recall@{k}": round(sum(r <= k for r in ranks) / len(ranks), 4) for k in TOP_K},
            "mrr": round(sum(1 / r for r in ranks) / len(ranks), 4)}


def half_query(doc: list[str], rng: random.Random) -> list[str]:
    keep = sorted(rng.sample(range(len(doc)), max(len(doc) // 2, 1)))
    return [doc[i] for i in keep]


def build(args) -> None:
    data = Path(args.data_dir)
    train = [l.split() for l in read_lines(data / "lm_train.txt")]
    model = FastText(train, vector_size=args.dim, window=5, min_count=args.min_count, sg=1,
                     min_n=3, max_n=6, bucket=args.bucket, epochs=args.epochs, workers=args.workers, seed=args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.wv.save(str(out / "fasttext.wordvectors"))
    print({"vocabulary": len(model.wv), "train_lines": len(train)})


def load(args):
    out = Path(args.out_dir)
    wv = KeyedVectors.load(str(out / "fasttext.wordvectors"))
    passages = read_lines(Path(args.data_dir) / "lm_train.txt") + read_lines(Path(args.data_dir) / "lm_val.txt")
    docs = [p.split() for p in passages]
    return wv, passages, docs


def search(args) -> None:
    wv, passages, docs = load(args)
    scores = EmbeddingIndex(wv, docs).scores([args.query.split()])[0]
    for i in np.argsort(-scores)[:args.top]:
        print(f"{scores[i]:.3f}  {passages[i]}")


def evaluate(args) -> None:
    wv, passages, docs = load(args)
    n_train = len(read_lines(Path(args.data_dir) / "lm_train.txt"))
    embeddings, tfidf = EmbeddingIndex(wv, docs), TfidfIndex(docs)

    rng = random.Random(args.seed)
    held_out = [i for i in range(n_train, len(docs)) if len(docs[i]) >= args.min_words]
    targets = rng.sample(held_out, min(args.queries, len(held_out)))
    queries = [half_query(docs[i], rng) for i in targets]

    ranks = lambda index: [rank_of(s, t) for s, t in zip(index.scores(queries), targets)]
    result = {
        "passages_indexed": len(docs), "queries": len(targets), "min_words": args.min_words,
        "query": "random half of the words of a held-out passage (FastText never saw it)",
        "fasttext_idf_mean": recall_report(ranks(embeddings)),
        "tfidf_word_overlap": recall_report(ranks(tfidf)),
    }
    write_json(Path(args.metrics), result)
    print(result)


def main():
    ap = argparse.ArgumentParser(description="Phase I passage retrieval with FastText")
    ap.add_argument("command", choices=["build", "search", "evaluate"])
    ap.add_argument("query", nargs="?", default="")
    ap.add_argument("--data-dir", default="data/padaccheda")
    ap.add_argument("--out-dir", default="models/padaccheda")
    ap.add_argument("--metrics", default="results/metrics/padaccheda_retrieval.json")
    ap.add_argument("--dim", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=30, help="Phase I text is small (~0.7M tokens); 5 epochs under-trains")
    ap.add_argument("--min-count", type=int, default=3)
    ap.add_argument("--bucket", type=int, default=300_000, help="n-gram hash buckets (gensim default 2M = 760 MB)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--queries", type=int, default=1000)
    ap.add_argument("--min-words", type=int, default=6)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    set_seed(args.seed)
    {"build": build, "search": search, "evaluate": evaluate}[args.command](args)


if __name__ == "__main__":
    main()
