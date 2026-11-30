"""Tests for the options synced from the katm_flake testbed: word_scoring,
keyphrase_scope="flake" (needs the optional `flake` library) and the clear
error when that library is missing.

    python -m pytest tests/test_flake_sync.py -q
"""
import os
import sys

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, '..', 'src'))

import numpy as np
import pytest

from katm.topic_model import KATM
from test_ported_options import DOCS


def _fit(**kw):
    m = KATM(n_topics=3, n_keyphrases=5, min_df=2, min_anchor_df=2, compute_doc_topic_probs=True,
             clustering_method="spherical_kmeans", **kw)
    return m, m.fit_transform(DOCS)


@pytest.mark.parametrize("scoring", ["similarity", "margin", "posterior"])
def test_word_scoring_runs_and_keeps_document_assignments(scoring):
    base, p0 = _fit()
    m, p = _fit(word_scoring=scoring)
    assert len(m.topics_) == 3 and all(len(w) > 0 for w in m.topics_.values())
    assert np.allclose(p0, p)   # word scoring only changes the displayed words


def test_bad_word_scoring():
    with pytest.raises(ValueError):
        _fit(word_scoring="nope")


def test_flake_scope_runs():
    m = KATM(n_topics=3, min_df=2, keyphrase_scope="flake", n_keyphrases_total=30,
             flake_kwargs={"min_df": 2, "max_df": 0.9}, clustering_method="spherical_kmeans")
    m.fit(DOCS)
    assert len(m.topics_) == 3


def test_flake_is_builtin_not_external():
    import katm.flake
    from katm._flake import flake_core
    assert flake_core().__name__ == "katm.flake.core"
    assert katm.flake.FLaKE is not None


def test_static_spec_rejects_non_flake_scope(monkeypatch):
    """A static model has no tokenizer/KeyBERT, so it is flake-scope only."""
    import types
    fake = types.ModuleType("model2vec")
    class _SM:
        dim = 8
        @classmethod
        def from_pretrained(cls, name, **kw): return cls()
        def encode(self, texts, batch_size=1024): return np.ones((len(texts), 8), dtype=np.float32)
    fake.StaticModel = _SM
    monkeypatch.setitem(sys.modules, "model2vec", fake)
    m = KATM(n_topics=3, embedding_model="model2vec:fake/potion", keyphrase_scope="global")
    with pytest.raises(ValueError, match="static"):
        m.fit(DOCS)


def test_flake_scope_exclude_names_drops_name_like_anchors():
    docs = DOCS * 3
    base = KATM(n_topics=3, min_df=2, keyphrase_scope="flake", n_keyphrases_total=40,
                flake_kwargs={"min_df": 2, "max_df": 0.9}, clustering_method="spherical_kmeans").fit(docs)
    m = KATM(n_topics=3, min_df=2, keyphrase_scope="flake", n_keyphrases_total=40,
             flake_kwargs={"min_df": 2, "max_df": 0.9, "exclude_names": True}, clustering_method="spherical_kmeans").fit(docs)
    assert len(m.topics_) == 3 and len(m.anchor_phrases_) > 0
    from katm.flake.core import name_like_phrases
    assert not (set(m.anchor_phrases_) & name_like_phrases(docs, base.anchor_phrases_))


def test_flake_scope_exclude_names_streaming_raises():
    with pytest.raises(NotImplementedError, match="exclude_names"):
        KATM(n_topics=3, min_df=2, keyphrase_scope="flake", streaming=True,
             flake_kwargs={"exclude_names": True}).fit(DOCS)
