"""Tests for FLaKEConfig, presets and the FLaKE estimator (offline, stub embedder)."""

import numpy as np
import pytest

from _stub import FakeEmbedder
import katm.flake as flake
from katm.flake import FLaKE, FLaKEConfig, PRESETS, extract_flake_keyphrases


def _toy_corpus():
    topics = {
        "space": "rocket orbit launch nasa satellite moon shuttle",
        "hockey": "hockey puck goalie playoff rink skate stanley",
        "crypto": "encryption key clipper chip algorithm cipher secure",
    }
    rng = np.random.RandomState(0)
    docs = []
    for li, words in enumerate(topics.values()):
        w = words.split()
        for _ in range(30 if li == 0 else 8):
            docs.append(" ".join(rng.choice(w, 12)) + ". " + " ".join(rng.choice(w, 12)) + ".")
    return docs, topics


KW = dict(ngram_range=(1, 1), min_df=2, max_df=0.9)


# ------------------------------------------------------------------ config
def test_every_preset_builds_a_valid_config():
    for name in PRESETS:
        model = FLaKE(preset=name, embedder=FakeEmbedder())
        assert isinstance(model.config, FLaKEConfig)


def test_unknown_preset_and_option_rejected():
    with pytest.raises(ValueError):
        FLaKE(preset="nope")
    with pytest.raises(TypeError):
        FLaKE(not_an_option=1)
    with pytest.raises(ValueError):
        FLaKE(relevance="cluster")
    with pytest.raises(ValueError):
        FLaKE(ngram_range=(2, 1))


def test_overrides_beat_preset_and_set_params_keeps_embedder():
    m = FLaKE(preset="semantic", embedder=FakeEmbedder(), idf_power=0.5)
    assert m.config.relevance == "dense" and m.config.idf_power == 0.5
    emb = m._get_embedder()
    m.set_params(n_keyphrases=7)
    assert m.config.n_keyphrases == 7 and m._get_embedder() is emb
    with pytest.raises(TypeError):
        m.set_params(bogus=1)


# ------------------------------------------------------------------ in-memory
def test_fit_matches_functional_api_and_populates_attributes():
    docs, topics = _toy_corpus()
    m = FLaKE(embedder=FakeEmbedder(), n_keyphrases=3, **KW).fit(docs)
    ref = extract_flake_keyphrases(docs, FakeEmbedder(), 3, **KW)
    assert m.keyphrases_ == ref
    assert {t for t, ws in topics.items() if set(m.keyphrases_) & set(ws.split())} == set(topics)
    assert len(m.gains_) == len(m.indices_) == 3
    assert [m.candidates_[i] for i in m.indices_] == m.keyphrases_
    assert m.keyphrase_embeddings_.shape == (3, m.candidate_embeddings_.shape[1])
    assert m.relevance_.shape == (len(docs), len(m.candidates_))
    assert m.coverage_ >= 0.9 and "selection" in m.timings_
    assert m.score_documents().shape == (len(docs),)
    assert "fitted=3" in repr(m)


@pytest.mark.parametrize("preset", ["default", "semantic", "transformer", "hybrid", "prose", "rare_topics"])
def test_presets_run_end_to_end(preset):
    docs, topics = _toy_corpus()
    m = FLaKE(preset=preset, embedder=FakeEmbedder(), n_keyphrases=4, min_df=2, max_df=0.9,
              ngram_range=(1, 1)).fit(docs)
    assert len(m.keyphrases_) == 4


def test_small_budget_preset_uses_themes():
    docs, _ = _toy_corpus()
    m = FLaKE(preset="small_budget", embedder=FakeEmbedder(), n_keyphrases=3, n_themes=3, **KW).fit(docs)
    assert len(m.keyphrases_) == 3 and m.info_["themes"]["labels"].shape == (len(docs),)


def test_exclude_names_drops_capitalised_tokens():
    docs = [f"Yesterday Dorothea walked to the harbour near the lighthouse. The tide was high {i}."
            for i in range(10)] + ["The lighthouse keeper repaired the lighthouse lamp."] * 10
    kw = dict(ngram_range=(1, 1), min_df=2, max_df=0.95)
    with_names = FLaKE(embedder=FakeEmbedder(), n_keyphrases=20, **kw).fit(docs)
    no_names = FLaKE(embedder=FakeEmbedder(), n_keyphrases=20, exclude_names=True, **kw).fit(docs)
    assert "dorothea" in with_names.candidates_ and "dorothea" not in no_names.candidates_


def test_reselect_matches_fresh_fit_and_leaves_state_alone():
    docs, _ = _toy_corpus()
    m = FLaKE(embedder=FakeEmbedder(), n_keyphrases=6, **KW).fit(docs)
    before = list(m.keyphrases_)
    assert m.reselect(3) == FLaKE(embedder=FakeEmbedder(), n_keyphrases=3, **KW).fit(docs).keyphrases_
    assert m.keyphrases_ == before
    with pytest.raises(RuntimeError):
        FLaKE(embedder=FakeEmbedder()).reselect(3)
    t = FLaKE(preset="small_budget", embedder=FakeEmbedder(), n_keyphrases=3, n_themes=3, **KW).fit(docs)
    with pytest.raises(NotImplementedError):
        t.reselect(2)


def test_empty_candidates_give_empty_result():
    m = FLaKE(embedder=FakeEmbedder(), n_keyphrases=5, ngram_range=(1, 1), min_df=2, max_df=0.9)
    m.fit(["alpha", "beta", "gamma"])
    assert m.keyphrases_ == [] and m.relevance_ is None and m.coverage_ is None
    with pytest.raises(RuntimeError):
        m.score_documents()


# ------------------------------------------------------------------ document mode
def test_fit_document_chunks_one_text():
    sents = ["The harbour tide rose slowly beneath the lighthouse lamp."] * 30 + \
            ["The farmers harvested wheat across the northern fields."] * 30
    text = " ".join(sents)
    m = FLaKE(preset="document", embedder=FakeEmbedder(), n_keyphrases=4, ngram_range=(1, 1),
              chunk_words=40).fit_document(text)
    assert 1 <= len(m.keyphrases_) <= 4 and m.relevance_.shape[0] > 1
    assert FLaKE(preset="document", embedder=FakeEmbedder()).fit_document("   ").keyphrases_ == []


# ------------------------------------------------------------------ streaming
def test_fit_stream_matches_functional_streaming():
    from katm.flake.stream import extract_flake_keyphrases_streaming
    docs, _ = _toy_corpus()
    kw = dict(ngram_range=(1, 2), min_df=2, max_df=0.9)
    m = FLaKE(preset="prose", embedder=FakeEmbedder(), n_keyphrases=6, **kw)
    m.fit_stream(docs, segment_words=None, shard_size=7, verbose=False)
    ref = extract_flake_keyphrases_streaming(docs, FakeEmbedder(), 6, segment_words=None, shard_size=7,
                                             verbose=False, **kw)
    assert m.keyphrases_ == ref
    assert m.coverage_ is not None and m.relevance_.shape[0] == len(docs)


def test_fit_stream_rejects_in_memory_only_options():
    docs, _ = _toy_corpus()
    for bad in (dict(coverage_unit="theme"), dict(objective="concave"), dict(doc_fit_power=2.0),
                dict(substring_dedup=True), dict(doc_encoder="distilled"), dict(exclude_names=True)):
        with pytest.raises(NotImplementedError):
            FLaKE(embedder=FakeEmbedder(), **bad).fit_stream(docs, verbose=False)


def test_fit_partitioned_resumes_and_matches_state(tmp_path):
    docs, _ = _toy_corpus()
    parts = [docs[:23], docs[23:]]
    kw = dict(ngram_range=(1, 2), min_df=2, max_df=0.9)
    m = FLaKE(embedder=FakeEmbedder(), n_keyphrases=6, **kw)
    m.fit_partitioned(parts, save_dir=str(tmp_path), segment_words=None, verbose=False)
    first = list(m.keyphrases_)
    assert len(first) == 6 and m.relevance_.shape[0] == len(docs)
    assert sorted(f.name for f in tmp_path.iterdir()) == ["part000.npz", "part001.npz"]
    m.fit_partitioned(parts, save_dir=str(tmp_path), segment_words=None, verbose=False)
    assert m.keyphrases_ == first


def test_contextual_embeddings_uses_selected_phrases():
    docs, _ = _toy_corpus()
    m = FLaKE(embedder=FakeEmbedder(), n_keyphrases=3, **KW)
    with pytest.raises(RuntimeError):
        m.contextual_embeddings(docs)
    m.fit(docs)
    E, info = m.contextual_embeddings(lambda: iter([(str(i), d) for i, d in enumerate(docs)]), max_occurrences=5)
    assert E.shape == (3, 64) and (info["occurrences_seen"] > 0).all()
