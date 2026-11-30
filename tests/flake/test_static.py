"""Static (Model2Vec) embedder support, offline: a fake model2vec module is injected."""
import sys
import types

import numpy as np
import pytest

from katm.flake import FLaKE, StaticEmbedder, as_embedder, is_static_spec
from test_model import _toy_corpus


@pytest.fixture
def fake_m2v(monkeypatch):
    import zlib
    mod = types.ModuleType("model2vec")

    class StaticModel:
        dim = 32

        @classmethod
        def from_pretrained(cls, name, **kw):
            o = cls(); o.name = name; return o

        def encode(self, texts, batch_size=1024):
            out = np.zeros((len(texts), self.dim), dtype=np.float32)   # NOT normalised, like the real thing
            for i, t in enumerate(texts):
                for w in t.lower().split():
                    out[i] += np.random.RandomState(zlib.crc32(w.strip(".,").encode())).randn(self.dim) * 3
            return out

    mod.StaticModel = StaticModel
    monkeypatch.setitem(sys.modules, "model2vec", mod)


def test_spec_detection():
    assert is_static_spec("model2vec:minishlab/potion-base-8M") and is_static_spec("static:/tmp/x")
    assert not is_static_spec("all-MiniLM-L6-v2") and not is_static_spec(None)


def test_static_embedder_is_l2_normalised(fake_m2v):
    e = as_embedder("model2vec:minishlab/potion-base-8M")
    assert isinstance(e, StaticEmbedder) and e.model_name == "minishlab/potion-base-8M"
    X = e.encode(["rocket orbit", "hockey puck"])
    assert X.shape == (2, 32) and np.allclose(np.linalg.norm(X, axis=1), 1, atol=1e-5)
    assert e.encode([]).shape == (0, 32)


def test_missing_model2vec_gives_clear_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "model2vec", None)
    with pytest.raises(ImportError, match="model2vec"):
        StaticEmbedder("x")


@pytest.mark.parametrize("doc_encoder", ["composed", "transformer"])
def test_flake_with_static_model(fake_m2v, doc_encoder):
    docs, topics = _toy_corpus()
    m = FLaKE(n_keyphrases=6, min_df=2, max_df=0.9, ngram_range=(1, 1), doc_encoder=doc_encoder,
              embedder="model2vec:fake").fit(docs)
    assert len(m.keyphrases_) > 0 and m.keyphrase_embeddings_.shape[0] == len(m.keyphrases_)
    assert m.coverage_ > 0


def test_tokenizer_chunking_needs_full_model(fake_m2v):
    docs, _ = _toy_corpus()
    with pytest.raises(ValueError, match="static"):
        FLaKE(n_keyphrases=3, min_df=2, max_df=0.9, doc_encoder="transformer", chunking="tokenizer",
              embedder="model2vec:fake").fit(docs)
