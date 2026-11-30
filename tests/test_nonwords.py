"""Tests for the non-word filter (nonword_filter and katm.text_cleaning).

    python -m pytest tests/test_nonwords.py -q
"""
import os
import sys

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, '..', 'src'))

import pytest

from katm.text_cleaning import ARCHAIC_EN, clean_documents, english_lexicon
from katm.topic_model import KATM

if not english_lexicon()[0]:
    pytest.skip("no English word list (NLTK wordnet/stopwords not installed)", allow_module_level=True)

# Every document shares real words; the junk is spread so that each junk type is present.
DOCS = [
    "The farmer fed the horses and the cattle. Dat der und wuz here. Thou hast xqzvb in the barn. Zorblax came.",
    "The farmer sold cheese and wool at the market. Dat der und wuz there. Hath he qwrtp? Highlander peddlers sang.",
    "Horses and cattle ate hay on the farm. Thee art good. The peddler sold jellyfish and cheese at the market.",
    "A highlander milked the cattle; the farmer thanked him. Est ist du et alle. Blorptastic things happened.",
]


def _tokens(text):
    import re
    return set(re.findall(r"[a-z]+", text.lower()))


def test_removes_dialect_foreign_archaic_and_gibberish():
    out, rep = clean_documents(DOCS, min_docs=2)
    kept = set().union(*[_tokens(d) for d in out])
    for junk in ("dat", "der", "und", "wuz", "thou", "thee", "hath", "hast", "xqzvb", "qwrtp",
                 "est", "ist", "alle", "blorptastic"):
        assert junk not in kept, junk
    # real words and plurals/inflections survive
    for good in ("farmer", "horses", "cattle", "cheese", "highlander", "peddler", "market"):
        assert good in kept, good
    assert rep["n_removed_types"] > 0 and 0 < rep["token_share_removed"] < 0.5


def test_rare_words_removed_by_min_docs_but_kept_with_one():
    # "jellyfish" is a real word occurring in a single document
    out2, _ = clean_documents(DOCS, min_docs=2)
    out1, _ = clean_documents(DOCS, min_docs=1)
    assert "jellyfish" not in " ".join(out2).lower()
    assert "jellyfish" in " ".join(out1).lower()


def test_removed_tokens_become_commas_and_alignment_is_kept():
    out, _ = clean_documents(DOCS)
    assert len(out) == len(DOCS)
    assert "dat" not in out[0].lower() and ", ," in out[0] or ",," in out[0].replace(" ", "")
    assert out[0].startswith("The farmer ,")      # shared words are byte-identical; the rare word "fed" became a comma
    assert ", the horses and the cattle." in out[0]


def test_keep_and_drop_and_lexicon():
    out, _ = clean_documents(DOCS, keep=["zorblax", "wuz"], drop=["cheese"], lexicon=["blorptastic"])
    text = " ".join(out).lower()
    assert "wuz" in text                    # keep wins over the dialect rule
    assert "cheese" not in text             # drop wins over the dictionary
    assert "blorptastic" not in text        # a lexicon word is valid but occurs in one doc only
    out2, _ = clean_documents(DOCS, lexicon=["zorblax"], min_docs=1)
    assert "zorblax" in " ".join(out2).lower()


def test_foreign_stopword_that_is_an_english_word_form_is_kept():
    # "met" is a Dutch stop word but also the past tense of "meet"; "can't" is a contraction
    docs = ["They met at noon and she can't wait.", "He met her again; they can't stay."]
    out, _ = clean_documents(docs, min_docs=2)
    kept = " ".join(out).lower()
    assert "met" in kept and "can't" in kept


def test_stop_words_are_exempt_from_min_docs():
    out, _ = clean_documents(["the farmer in the barn", "a farmer on the farm"], min_docs=2)
    assert "in" in out[0].lower().split() and "on" in out[1].lower().split()


def test_plural_forms_count_together_for_min_docs():
    out, _ = clean_documents(["one peddler came", "two peddlers left"], min_docs=2)
    assert "peddler" in out[0] and "peddlers" in out[1]


def test_min_docs_is_clamped_to_corpus_size():
    out, _ = clean_documents(["the farmer fed the horses"], min_docs=5)
    assert "farmer" in out[0] and "horses" in out[0]


def test_empty_input():
    out, rep = clean_documents([])
    assert out == [] and rep["n_types"] == 0


def test_other_language_needs_lexicon():
    with pytest.raises(ValueError):
        clean_documents(["der Hund lief"], language="german")
    out, _ = clean_documents(["der Hund lief xyzzy", "der Hund schlief"], language="german",
                             lexicon=["der", "hund", "lief", "schlief"], min_docs=1)
    assert "xyzzy" not in out[0] and "Hund" in out[0]


def test_archaic_list_does_not_contain_modern_words():
    assert "ought" not in ARCHAIC_EN and "art" in ARCHAIC_EN


def test_flag_must_be_bool_and_min_docs_valid():
    with pytest.raises(TypeError):
        KATM(nonword_filter="yes")
    with pytest.raises(ValueError):
        KATM(nonword_filter=True, nonword_min_docs=0)
    assert KATM().nonword_filter is False


def test_streaming_not_supported():
    with pytest.raises(NotImplementedError):
        KATM(streaming=True, nonword_filter=True).fit(DOCS)


def test_katm_fit_keeps_nonwords_out_of_topics():
    docs = DOCS * 5
    base = dict(n_topics=2, n_keyphrases=4, min_df=2, min_anchor_df=2, max_anchor_df_ratio=1.0,
                anchor_dedup_threshold=None)
    m = KATM(nonword_filter=True, **base).fit(docs)
    shown = {w.lower() for ws in m.topics_.values() for w in [x if isinstance(x, str) else x[0] for x in ws]}
    assert not shown & {"dat", "der", "und", "wuz", "xqzvb", "qwrtp", "hath", "thou"}
    assert m.nonword_report_["n_removed_types"] > 0
    assert KATM(**base).fit(docs).nonword_report_ is None        # off by default: no cleaning, no report
