"""Tests for passage retrieval (tiny FastText model, CPU)."""
import random

import numpy as np
from gensim.models import FastText

from src.padaccheda.retrieval import EmbeddingIndex, TfidfIndex, half_query, idf_weights, rank_of, recall_report

DOCS = [
    "रामः वनं गच्छति".split(),
    "सीता गृहं गच्छति".split(),
    "अग्निः जलं दहति".split(),
    "राजा धर्मं पालयति".split(),
]


def test_rank_of_counts_strictly_better_scores():
    scores = np.array([0.2, 0.9, 0.5, 0.5])
    assert rank_of(scores, 1) == 1
    assert rank_of(scores, 2) == 2 and rank_of(scores, 3) == 2    # a tie does not outrank
    assert rank_of(scores, 0) == 4


def test_recall_report():
    report = recall_report([1, 3, 12, 6])
    assert report["recall@1"] == 0.25 and report["recall@5"] == 0.5 and report["recall@10"] == 0.75
    assert report["mrr"] == round((1 + 1 / 3 + 1 / 12 + 1 / 6) / 4, 4)


def test_idf_gives_rare_words_more_weight():
    idf = idf_weights(DOCS)
    assert idf["गच्छति"] < idf["रामः"]


def test_tfidf_finds_the_document_sharing_most_words():
    index = TfidfIndex(DOCS)
    scores = index.scores([["जलं", "दहति"]])[0]
    assert int(scores.argmax()) == 2


def test_embedding_index_returns_unit_vectors_and_handles_unseen_words():
    model = FastText(DOCS * 20, vector_size=16, min_count=1, epochs=2, workers=1, seed=1)
    index = EmbeddingIndex(model.wv, DOCS)
    assert np.allclose(np.linalg.norm(index.matrix, axis=1), 1, atol=1e-5)
    scores = index.scores([["रामस्य", "वनं"]])           # first word never seen
    assert scores.shape == (1, len(DOCS)) and np.isfinite(scores).all()


def test_half_query_keeps_order_and_half_the_words():
    doc = [str(i) for i in range(10)]
    query = half_query(doc, random.Random(0))
    assert len(query) == 5 and query == sorted(query, key=doc.index)
