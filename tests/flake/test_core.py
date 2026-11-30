"""Ported unit tests for the numerical core, streaming and semantic search
(no model download: a hashed stub embedder stands in for sentence-transformers).

    python -m pytest tests -q
"""
import numpy as np
import pytest
import scipy.sparse as sp

from _stub import FakeEmbedder
from katm.flake.common import build_candidates, chunk_corpus, chunk_text_by_words
from katm.flake.core import (_topn_per_row, occurrence_relevance, remove_common_directions,
                        select_facility_location)


# ----------------------------------------------------------------- selector
def test_facility_location_prefers_coverage_over_duplicates():
    # docs 0-5 are about A (cands 0,1 near-duplicates), docs 6-8 about B (cand 2)
    R = np.zeros((9, 3))
    R[:6, 0] = 0.9
    R[:6, 1] = 0.88
    R[6:, 2] = 0.7
    sel, gains = select_facility_location(sp.csr_matrix(R), 2)
    assert sel == [0, 2], sel  # a modular/vote ranking would return [0, 1]
    assert gains[0] == pytest.approx(5.4) and gains[1] == pytest.approx(2.1)


def test_relevance_weight_recovers_modular_ranking():
    R = np.zeros((9, 3)); R[:6, 0] = 0.9; R[:6, 1] = 0.88; R[6:, 2] = 0.7
    sel, _ = select_facility_location(sp.csr_matrix(R), 2, relevance_weight=10.0)
    assert sel == [0, 1]


def test_concave_objective_and_fill():
    R = np.zeros((4, 3)); R[:, 0] = 1.0; R[0, 1] = 0.5
    sel, gains = select_facility_location(sp.csr_matrix(R), 3, objective="concave")
    assert sel[0] == 0 and set(sel) == {0, 1, 2}
    sel_f, gains_f = select_facility_location(sp.csr_matrix(R), 3)
    assert sel_f[0] == 0 and gains_f[1:] == [0.0, 0.0]  # facility saturated -> filled


def test_lazy_greedy_matches_naive_greedy():
    rng = np.random.RandomState(0)
    R = sp.random(200, 60, density=0.05, random_state=rng, format="csr")
    sel, _ = select_facility_location(R, 15)
    D = R.toarray(); cur = np.zeros(200); naive = []
    for _ in range(15):
        g = np.maximum(D - cur[:, None], 0).sum(axis=0); g[naive] = -1
        i = int(np.argmax(g))
        if g[i] <= 0:
            break
        naive.append(i); cur = np.maximum(cur, D[:, i])
    assert sel[:len(naive)] == naive


def test_redundancy_threshold_blocks_near_duplicates():
    R = np.zeros((4, 3)); R[:2, 0] = 1; R[2:, 1] = 0.9; R[2:, 2] = 0.8
    E = np.array([[1, 0], [0.999, 0.0447], [0, 1]], dtype=np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    sel, _ = select_facility_location(sp.csr_matrix(R), 2, cand_emb=E, redundancy_threshold=0.95)
    assert sel == [0, 2]


# ----------------------------------------------------------------- graph
def test_topn_per_row():
    R = sp.csr_matrix(np.array([[0.1, 0.5, 0.3, 0.0], [0.9, 0.0, 0.2, 0.8]]))
    T = _topn_per_row(R, 2).toarray()
    assert np.allclose(T, [[0, 0.5, 0.3, 0], [0.9, 0, 0, 0.8]])


def test_occurrence_relevance_is_max_over_chunks_and_only_where_present():
    chunk_term = sp.csr_matrix(np.array([[1, 0], [1, 1], [0, 1]]))  # chunks 0,1 -> doc 0; chunk 2 -> doc 1
    owner = np.array([0, 0, 1])
    cand = np.eye(2, dtype=np.float32)
    vecs = np.array([[0.2, 0.0], [0.6, 0.8], [0.0, 1.0]], dtype=np.float32)
    R = occurrence_relevance(chunk_term, vecs, cand, owner, 2).toarray()
    assert np.allclose(R, [[0.6, 0.8], [0.0, 1.0]])


def test_remove_common_directions_unit_norm():
    E = np.random.RandomState(1).randn(50, 8).astype(np.float32) + 3
    Z = remove_common_directions(E, 1)
    assert np.allclose(np.linalg.norm(Z, axis=1), 1, atol=1e-5)
    assert abs(Z.mean(axis=0) @ np.ones(8)) < abs(E.mean(axis=0) @ np.ones(8))


# ----------------------------------------------------------------- common
def test_word_chunker_and_corpus_index():
    text = " ".join(f"Sentence number {i} is here." for i in range(100))
    chunks = chunk_text_by_words(text, 50)
    assert len(chunks) > 1 and all(len(c.split()) <= 50 for c in chunks)
    assert " ".join(chunks).split() == text.split()
    allc, owner, starts = chunk_corpus(["a b", text], lambda t: chunk_text_by_words(t, 50))
    assert owner[0] == 0 and (owner[1:] == 1).all() and starts.tolist() == [0, 1]


def test_build_candidates_df_gate():
    docs = ["apple banana", "apple cherry", "apple banana", "durian"]
    cands, cv = build_candidates(docs, (1, 1), "english", min_df=2, max_df=0.7)
    assert cands == ["banana"]  # apple too frequent (3/4 > 0.7), cherry/durian too rare
    assert cv.transform(["banana split"]).sum() == 1


# ----------------------------------------------------------------- end-to-end
def _toy_corpus():
    topics = {
        "space": "rocket orbit launch nasa satellite moon shuttle",
        "hockey": "hockey puck goalie playoff rink skate stanley",
        "crypto": "encryption key clipper chip algorithm cipher secure",
    }
    rng = np.random.RandomState(0)
    docs, labels = [], []
    for li, words in enumerate(topics.values()):
        w = words.split()
        for _ in range(30 if li == 0 else 8):  # imbalanced: space dominates
            docs.append(" ".join(rng.choice(w, 12)) + ". " + " ".join(rng.choice(w, 12)) + ".")
            labels.append(li)
    return docs, labels, topics


def test_flake_end_to_end_covers_minority_topics():
    from katm.flake import extract_flake_keyphrases
    docs, _, topics = _toy_corpus()
    # (the hashed fake embedder is not semantic, so transformer+dense - which
    # scores phrases against whole-chunk vectors - is only checked for real
    # models in the benchmark)
    for enc, rel in (("composed", "dense"), ("composed", "occurrence"), ("transformer", "occurrence")):
        out, info = extract_flake_keyphrases(docs, FakeEmbedder(), 3, ngram_range=(1, 1), min_df=2,
                                             max_df=0.9, doc_encoder=enc, relevance=rel,
                                             return_details=True)
        hit = {t for t, ws in topics.items() if set(out) & set(ws.split())}
        assert hit == set(topics), (enc, rel, out)
        assert info["doc_coverage"] >= 0.9


# ----------------------------------------------------------------- theme coverage
def test_theme_relevance_contrast_and_weights():
    from katm.flake.core import theme_relevance
    # docs 0-3 in one tight cluster, 4-5 in another (chunk vectors = doc vectors)
    vecs = np.array([[1, 0], [1, 0.05], [1, -0.05], [1, 0.02], [0, 1], [0.05, 1]], dtype=np.float32)
    owner = np.arange(6)
    R = np.zeros((6, 3)); R[:4, 0] = 0.8; R[4:, 1] = 0.6; R[:, 2] = 0.5  # cand 2 everywhere
    G, labels, w = theme_relevance(sp.csr_matrix(R), vecs, owner, 6, 2, contrast=True, weighting="sqrt")
    assert len(set(labels[:4])) == 1 and labels[4] == labels[5] != labels[0]
    G = G.toarray()
    t0, t1 = labels[0], labels[4]
    assert G[t0, 0] == pytest.approx(0.8) and G[t1, 1] == pytest.approx(0.6)
    assert G[:, 2].max() == 0  # uniform phrase has zero contrast
    assert w[t0] == pytest.approx(2.0) and w[t1] == pytest.approx(np.sqrt(2))


def test_theme_mode_end_to_end_and_document_mode_unchanged():
    from katm.flake import extract_flake_keyphrases
    docs, _, topics = _toy_corpus()
    kw = dict(ngram_range=(1, 1), min_df=2, max_df=0.9)
    out, info = extract_flake_keyphrases(docs, FakeEmbedder(), 3, coverage_unit="theme", n_themes=3,
                                         return_details=True, **kw)
    assert len(out) == 3 and info["themes"]["labels"].shape == (len(docs),)
    a = extract_flake_keyphrases(docs, FakeEmbedder(), 5, **kw)
    b = extract_flake_keyphrases(docs, FakeEmbedder(), 5, coverage_unit="document", **kw)
    assert a == b
    with pytest.raises(ValueError):
        extract_flake_keyphrases(docs, FakeEmbedder(), 3, coverage_unit="cluster", **kw)


# ----------------------------------------------------------------- contiguous candidates / names
def test_contiguous_analyzer_no_cross_stopword_ngrams():
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    from katm.flake.common import ContiguousNgramAnalyzer, ARCHAIC_STOPWORDS
    an = ContiguousNgramAnalyzer(set(ENGLISH_STOP_WORDS) | ARCHAIC_STOPWORDS, (1, 2))
    out = an('I think he meant it. "Love, love!" Thou art the red-brick house; I\'ll walk to old London Bridge.')
    assert "think meant" not in out and "love love" not in out and "thou" not in out
    assert "red-brick house" in out and "london bridge" in out and "ll" not in out


def test_build_candidates_contiguous_and_default_unchanged():
    docs = ["he would think it meant war", "think it meant peace", "they think it meant nothing"] * 2
    c_default, _ = build_candidates(docs, (1, 2), "english", min_df=2, max_df=1.0)
    c_contig, cv = build_candidates(docs, (1, 2), "english", min_df=2, max_df=1.0, contiguous=True)
    assert "think meant" in c_default          # sklearn behaviour (kept as default)
    assert "think meant" not in c_contig and "think" in c_contig
    assert cv.transform(["I think so"]).sum() == 1


def test_name_like_phrases():
    from katm.flake.core import name_like_phrases
    docs = ["Yesterday we met Dorothea in London and the house was old. Then Dorothea left London."] * 6
    out = name_like_phrases(docs, ["dorothea", "london", "house", "old house"], min_count=3)
    assert out == {"dorothea", "london"}


# ----------------------------------------------------------------- streaming
def test_streaming_matches_in_memory_and_prunes_safely(tmp_path):
    from katm.flake import extract_flake_keyphrases
    from katm.flake.stream import extract_flake_keyphrases_streaming, iter_text_files
    docs, _, _ = _toy_corpus()
    kw = dict(ngram_range=(1, 2), min_df=2, max_df=0.9)
    a = extract_flake_keyphrases(docs, FakeEmbedder(), 6, contiguous_ngrams=True, **kw,
                                 extra_stop_words=__import__("katm.flake.common",
                                                             fromlist=["x"]).ARCHAIC_STOPWORDS)
    b, info = extract_flake_keyphrases_streaming(docs, FakeEmbedder(), 6, segment_words=None, shard_size=7,
                                                 verbose=False, return_details=True, **kw)
    assert a == b and info["n_passages"] == len(docs)
    # documents from files, two workers, forced pruning of the n-gram counter
    for i, d in enumerate(docs):
        (tmp_path / f"d{i:03d}.txt").write_text(d)
    c, info2 = extract_flake_keyphrases_streaming(lambda: iter_text_files(str(tmp_path / "*.txt")),
                                                  FakeEmbedder(), 6, segment_words=None, shard_size=5,
                                                  n_jobs=2, max_counter_items=20, verbose=False,
                                                  return_details=True, **kw)
    assert len(c) == 6 and info2["prune_floor"]["ngram"] >= 1
    assert set(info2["candidates"]) <= set(info["candidates"])   # pruning never adds phrases


def test_streaming_transformer_encoder_matches_in_memory_and_plan():
    from katm.flake import extract_flake_keyphrases, plan_semantic_run
    from katm.flake.common import ARCHAIC_STOPWORDS
    from katm.flake.stream import extract_flake_keyphrases_streaming
    docs, _, _ = _toy_corpus()
    kw = dict(ngram_range=(1, 2), min_df=2, max_df=0.9)
    for rel in ("occurrence", "hybrid"):
        a = extract_flake_keyphrases(docs, FakeEmbedder(), 6, contiguous_ngrams=True, extra_stop_words=ARCHAIC_STOPWORDS,
                                     doc_encoder="transformer", relevance=rel, **kw)
        b = extract_flake_keyphrases_streaming(docs, FakeEmbedder(), 6, segment_words=None, doc_encoder="transformer",
                                               relevance=rel, dense_backend="exact", n_jobs=2, verbose=False, **kw)
        assert a == b, rel
    plan = plan_semantic_run(12_000_000, 34_000, budget_minutes=30)
    assert plan["recommended_backend"] in ("exact", "faiss-hnsw") and plan["suggested_parts"] >= 1


def test_doc_fit_gating_and_substring_dedup():
    """doc_fit_power / substring_dedup are opt-in; defaults are unchanged."""
    import numpy as np
    import scipy.sparse as sp
    from katm.flake.core import select_facility_location
    R = sp.csr_matrix(np.array([[1.0, 0.9, 0.0], [1.0, 0.9, 0.2], [0.0, 0.0, 0.8]]))
    names = ["anxiety", "anxiety attack", "sleep"]
    a, _ = select_facility_location(R, 2)
    b, _ = select_facility_location(R, 2, candidate_names=names)
    assert a == [0, 2] and b == [0, 2]
    c, _ = select_facility_location(R, 3, candidate_names=names)
    assert 1 not in c          # "anxiety attack" contains the selected "anxiety"


def test_leave_one_out_closed_form_matches_brute_force():
    import numpy as np
    import scipy.sparse as sp
    from katm.flake.core import composed_chunk_vectors, occurrence_relevance
    rng = np.random.default_rng(0)
    E = rng.normal(size=(6, 4)); E /= np.linalg.norm(E, axis=1, keepdims=True)
    T = sp.csr_matrix(np.array([[2, 1, 0, 1, 0, 0], [0, 1, 3, 0, 0, 1], [0, 0, 0, 0, 1, 0]], dtype=float))
    df = np.array([1, 2, 1, 1, 1, 1]); owner = np.array([0, 1, 2])
    V, W, N = composed_chunk_vectors(T, E, df, 3, return_parts=True)
    R = occurrence_relevance(T, V, E, owner, 3, loo_weights=W, loo_norms=N).toarray()
    Wd = W.toarray()
    for d in range(3):
        raw = Wd[d] @ E
        for c in np.nonzero(Wd[d])[0]:
            rest = raw - Wd[d, c] * E[c]
            want = 0.0 if np.linalg.norm(rest) < 1e-9 else max(0.0, rest @ E[c] / np.linalg.norm(rest))
            assert abs(R[d, c] - want) < 1e-5
