"""The unified POS-filter pattern: <thing>_pos_filter (bool) + <thing>_pos (spaCy universal POS / aliases),
for English, German and French. Uses the real spaCy models (en_core_web_sm, de_core_news_sm, fr_core_news_sm)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from katm import KATM
from katm.pos_filter import resolve_language, resolve_pos, check_flag
from katm.utils import build_pos_vocab, extract_content_words

spacy = pytest.importorskip("spacy")


def _have(model):
    try:
        spacy.load(model)
        return True
    except OSError:
        return False


needs = {lang: pytest.mark.skipif(not _have(m), reason=f"{m} not installed")
         for lang, m in (("english", "en_core_web_sm"), ("german", "de_core_news_sm"), ("french", "fr_core_news_sm"))}


# ── specification parsing ────────────────────────────────────────────────
def test_resolve_pos_aliases_and_upos():
    assert resolve_pos("nouns") == {"NOUN"}
    assert resolve_pos(["nouns", "Adjectives"]) == {"NOUN", "ADJ"}
    assert resolve_pos("NOUN,VERB") == {"NOUN", "VERB"}
    assert resolve_pos("proper nouns, verbs") == {"PROPN", "VERB"}
    assert resolve_pos(("noun", "PROPN", "aux")) == {"NOUN", "PROPN", "AUX"}


@pytest.mark.parametrize("bad", ["", [], None, "nounz", ["NN"], "VVFIN"])
def test_resolve_pos_rejects_unknown(bad):
    with pytest.raises(ValueError):
        resolve_pos(bad)


def test_language_codes():
    assert [resolve_language(x) for x in ("en", "DE", "fr", "english", "german", "french")] == \
           ["english", "german", "french", "english", "german", "french"]
    assert resolve_language("spanish") == "spanish"


def test_flag_must_be_bool_and_old_string_option_is_gone():
    assert check_flag(True, "x_pos_filter") is True and check_flag(False, "x_pos_filter") is False
    with pytest.raises(TypeError, match="content_pos"):
        check_flag("paper_restricted", "content_pos_filter")
    with pytest.raises(TypeError):
        KATM(content_pos_filter="paper_restricted")


def test_katm_params_normalised():
    m = KATM(language="de", keyphrase_pos_filter=True, keyphrase_pos="nouns", content_pos_filter=True,
             content_pos=["adjectives", "NOUN"])
    assert m.language == "german" and m.keyphrase_pos == ["NOUN"] and m.content_pos == ["ADJ", "NOUN"]
    assert KATM().keyphrase_pos_filter is False and KATM().content_pos_filter is False
    with pytest.raises(ValueError):
        KATM(keyphrase_pos="adjectivez")


def test_deprecated_alias_warns():
    with pytest.warns(DeprecationWarning):
        m = KATM(keybert_candidate_pos_filter=True)
    assert m.keyphrase_pos_filter is True


# ── real spaCy behaviour, per language ───────────────────────────────────
@needs["english"]
def test_keyphrase_vocab_english():
    docs = ["The tall captain quickly escaped the clouded skies while engineers repaired old engines."]
    nouns = build_pos_vocab(docs, "english", (1, 1), "nouns")
    verbs = build_pos_vocab(docs, "english", (1, 1), "verbs")
    assert {"captain", "skies", "engineers", "engines"} <= nouns and "escaped" not in nouns
    assert {"escaped", "repaired"} <= verbs and "captain" not in verbs


@needs["german"]
def test_keyphrase_vocab_german():
    docs = ["Der alte Kapitän reparierte gestern das große Schiff im Hafen."]
    nouns = build_pos_vocab(docs, "de", (1, 1), "nouns")
    verbs = build_pos_vocab(docs, "german", (1, 1), ["verbs"])
    assert {"kapitän", "schiff", "hafen"} <= nouns and "reparierte" not in nouns
    assert "reparierte" in verbs and "schiff" not in verbs


@needs["french"]
def test_keyphrase_vocab_french():
    docs = ["Le vieux capitaine répare le grand bateau dans le port."]
    nouns = build_pos_vocab(docs, "fr", (1, 1), "nouns")
    adjs = build_pos_vocab(docs, "french", (1, 1), "adjectives")
    assert {"capitaine", "bateau", "port"} <= nouns and "vieux" not in nouns
    assert "vieux" in adjs or "grand" in adjs


@pytest.mark.parametrize("lang,docs,noun,verb", [
    ("english", ["The captain repaired the ship in the harbour.", "A captain sails the ship."] * 2, "captain", "repaired"),
    ("german", ["Der Kapitän reparierte das Schiff im Hafen.", "Ein Kapitän segelte das Schiff."] * 2, "kapitän", "reparierte"),
    ("french", ["Le capitaine répare le bateau dans le port.", "Un capitaine navigue sur le bateau."] * 2, "capitaine", "répare"),
])
def test_content_words_pos_per_language(lang, docs, noun, verb):
    if not _have({"english": "en_core_web_sm", "german": "de_core_news_sm", "french": "fr_core_news_sm"}[lang]):
        pytest.skip("spaCy model missing")
    only_nouns = set(extract_content_words(docs, min_df=2, method="spacy", language=lang, pos="nouns"))
    broad = set(extract_content_words(docs, min_df=2, method="spacy", language=lang))
    assert noun in only_nouns and verb not in only_nouns
    assert only_nouns <= broad


def test_content_pos_with_tfidf_warns():
    docs = ["alpha beta gamma", "alpha delta epsilon", "beta delta zeta", "gamma epsilon zeta"] * 2
    with pytest.warns(UserWarning, match="POS"):
        extract_content_words(docs, min_df=1, method="tfidf", pos="nouns")


@needs["english"]
def test_katm_end_to_end_all_scopes_with_pos_filter():
    docs = ["The striker scored a late goal and the crowd cheered loudly.",
            "The goalkeeper saved a penalty in the final match.",
            "Central banks raised interest rates as inflation climbed.",
            "The economy slowed while unemployment rose again.",
            "Scientists discovered a new planet orbiting a distant star.",
            "The telescope captured images of a galaxy far away."] * 4
    for scope, extra in (("per_document", {}), ("global", {}), ("flake", {"flake_kwargs": {"min_df": 2, "max_df": 0.9}})):
        m = KATM(n_topics=3, min_df=2, min_anchor_df=2, n_keyphrases=3, keyphrase_scope=scope, n_keyphrases_total=30,
                 keyphrase_pos_filter=True, keyphrase_pos="nouns", content_words_method="spacy",
                 content_pos_filter=True, content_pos=["nouns"], clustering_method="spherical_kmeans", **extra)
        m.fit(docs)
        assert len(m.topics_) == 3, scope
        from katm.utils import build_pos_vocab as bpv
        allowed = bpv(docs, "english", (1, 2), "nouns")
        assert set(m.anchor_phrases_) <= allowed, scope
        assert not ({"scored", "cheered", "raised", "rose"} & set(m.content_words_)), scope


@needs["english"]
def test_flake_candidate_pos_including_contiguous():
    docs = ["The striker scored a goal and the crowd cheered.", "Inflation climbed as banks raised rates."] * 6
    from katm.flake.common import build_candidates
    for contiguous in (False, True):
        cands, _ = build_candidates(docs, (1, 1), "english", 2, 0.95, pos_filter=True, contiguous=contiguous, pos="nouns")
        assert "striker" in cands and "scored" not in cands and "cheered" not in cands, contiguous
        verbs, _ = build_candidates(docs, (1, 1), "english", 2, 0.95, pos_filter=True, contiguous=contiguous, pos="verbs")
        assert "scored" in verbs and "striker" not in verbs, contiguous
