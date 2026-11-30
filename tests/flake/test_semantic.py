"""FAISS backends, semantic relevance and partitioned resume (skipped without faiss)."""
import numpy as np
import pytest

from _stub import FakeEmbedder
from test_core import _toy_corpus

faiss = pytest.importorskip("faiss")

def _rand_unit(n, d, seed):
    X = np.random.RandomState(seed).randn(n, d).astype(np.float32)
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def test_semantic_relevance_exact_matches_dense_relevance_and_faiss_flat():
    from katm.flake.core import dense_relevance
    from katm.flake.semantic import SemanticIndex, semantic_relevance
    E, V = _rand_unit(300, 16, 0), _rand_unit(120, 16, 1)
    owner = np.sort(np.random.RandomState(2).randint(0, 40, 120)); owner[:40] = np.arange(40); owner.sort()
    w = np.random.RandomState(3).rand(300).astype(np.float32)
    ref = dense_relevance(V, E, owner, 40, 5, cand_weight=w).toarray()
    ex = semantic_relevance(V, owner, 40, SemanticIndex(E, "exact"), 5, weight=w).toarray()
    assert np.allclose(ref, ex, atol=1e-6)
    fl = semantic_relevance(V, owner, 40, SemanticIndex(E, "faiss-flat"), 5, weight=w, oversample=60).toarray()
    assert np.allclose(ref, fl, atol=1e-5)


def test_hnsw_recall_and_pickling():
    import pickle
    from katm.flake.semantic import SemanticIndex
    E, Q = _rand_unit(5000, 32, 4), _rand_unit(200, 32, 5)
    I_ex, _ = SemanticIndex(E, "exact").search(Q, 10)
    h = pickle.loads(pickle.dumps(SemanticIndex(E, "faiss-hnsw")))
    I_h, _ = h.search(Q, 10)
    recall = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(I_ex, I_h)])
    assert recall > 0.9


def test_in_memory_dense_backends_and_hybrid():
    from katm.flake import extract_flake_keyphrases
    docs, _, topics = _toy_corpus()
    kw = dict(ngram_range=(1, 1), min_df=2, max_df=0.9, relevance="dense")
    a = extract_flake_keyphrases(docs, FakeEmbedder(), 5, **kw)
    b = extract_flake_keyphrases(docs, FakeEmbedder(), 5, dense_backend="faiss-flat", **kw)
    assert a == b
    c, info = extract_flake_keyphrases(docs, FakeEmbedder(), 5, ngram_range=(1, 1), min_df=2, max_df=0.9,
                                       relevance="hybrid", return_details=True)
    assert len(c) == 5 and info["relevance"].getnnz(axis=1).max() <= 10


def test_streaming_dense_matches_in_memory_and_partitioned_resume(tmp_path):
    from katm.flake import extract_flake_keyphrases
    from katm.flake.common import ARCHAIC_STOPWORDS
    from katm.flake.stream import (extract_flake_keyphrases_streaming,
                                                         extract_flake_keyphrases_partitioned)
    docs, _, _ = _toy_corpus()
    kw = dict(ngram_range=(1, 2), min_df=2, max_df=0.9)
    a = extract_flake_keyphrases(docs, FakeEmbedder(), 6, contiguous_ngrams=True,
                                 extra_stop_words=ARCHAIC_STOPWORDS, relevance="dense", **kw)
    b = extract_flake_keyphrases_streaming(docs, FakeEmbedder(), 6, segment_words=None, relevance="dense",
                                           dense_backend="exact", verbose=False, **kw)
    assert a == b
    c = extract_flake_keyphrases_streaming(docs, FakeEmbedder(), 6, segment_words=None, relevance="hybrid",
                                           dense_backend="faiss-hnsw", verbose=False, **kw)
    assert len(c) == 6
    parts = [docs[:23], docs[23:]]
    p1, i1 = extract_flake_keyphrases_partitioned(parts, FakeEmbedder(), 6, save_dir=str(tmp_path),
                                                  segment_words=None, verbose=False, return_details=True, **kw)
    assert len(p1) == 6 and i1["relevance"].shape[0] == len(docs)
    assert sorted(f.name for f in tmp_path.iterdir()) == ["part000.npz", "part001.npz"]
    p2 = extract_flake_keyphrases_partitioned(parts, FakeEmbedder(), 6, save_dir=str(tmp_path),
                                              segment_words=None, verbose=False, **kw)   # resumes from disk
    assert p1 == p2


