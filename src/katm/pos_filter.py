"""One shared pattern for every part-of-speech filter in KATM.

Every POS filter is two parameters:

    <thing>_pos_filter : bool   switch the filter on or off
    <thing>_pos        : which parts of speech to KEEP (used only when the filter is on)

    keyphrase_pos_filter / keyphrase_pos   which candidate keyphrases (anchors) are allowed
    content_pos_filter   / content_pos     which words may appear as topic words

``*_pos`` takes spaCy's universal POS tags (https://universaldependencies.org/u/pos/),
which every spaCy pipeline for English, German and French maps its own tagset onto,
so one specification works for all three languages. Plain-English aliases are accepted
too::

    "nouns"                       -> NOUN
    ["nouns", "adjectives"]       -> NOUN, ADJ
    "NOUN,VERB"                   -> NOUN, VERB            (comma or space separated)
    ("NOUN", "PROPN")             -> NOUN, PROPN

Aliases: nouns, proper_nouns (names), verbs, auxiliaries, adjectives, adverbs,
numerals, pronouns, determiners, adpositions, conjunctions, particles, interjections.
The raw spaCy names (NOUN, PROPN, VERB, AUX, ADJ, ADV, NUM, PRON, DET, ADP, CCONJ,
SCONJ, PART, INTJ, SYM, X) are accepted in any case.

``language`` ("english", "german", "french", or "en"/"de"/"fr") selects the spaCy
pipeline: en_core_web_sm, de_core_news_sm, fr_core_news_sm. Install with
``python -m spacy download <model>``.

For keyphrases the filter is applied to the phrase *head*, i.e. the last token (right-
headed phrases, as in English and German "machine learning", "Bundesregierung"), and
phrases containing stop words, punctuation or non-alphabetic tokens are dropped. French
modifiers follow the noun ("voiture rouge"), so for French bigrams include adjectives as
well (``keyphrase_pos=["nouns", "adjectives"]``) or use unigrams.

This module has no heavy dependencies; spaCy is imported only when a model is loaded.
"""
from __future__ import annotations

from typing import Dict, FrozenSet, Iterable, Optional, Sequence, Union

UPOS = frozenset({"ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM",
                  "PART", "PRON", "PROPN", "PUNCT", "SCONJ", "SYM", "VERB", "X"})

POS_ALIASES: Dict[str, str] = {
    "noun": "NOUN", "nouns": "NOUN",
    "proper_noun": "PROPN", "proper_nouns": "PROPN", "propn": "PROPN", "name": "PROPN", "names": "PROPN",
    "verb": "VERB", "verbs": "VERB",
    "aux": "AUX", "auxiliary": "AUX", "auxiliaries": "AUX",
    "adj": "ADJ", "adjective": "ADJ", "adjectives": "ADJ",
    "adv": "ADV", "adverb": "ADV", "adverbs": "ADV",
    "num": "NUM", "numeral": "NUM", "numerals": "NUM", "number": "NUM", "numbers": "NUM",
    "pron": "PRON", "pronoun": "PRON", "pronouns": "PRON",
    "det": "DET", "determiner": "DET", "determiners": "DET",
    "adp": "ADP", "adposition": "ADP", "adpositions": "ADP", "preposition": "ADP", "prepositions": "ADP",
    "conjunction": "CCONJ", "conjunctions": "CCONJ",
    "part": "PART", "particle": "PART", "particles": "PART",
    "intj": "INTJ", "interjection": "INTJ", "interjections": "INTJ",
}

#: What the POS-based content-word methods keep when ``content_pos_filter=False``.
BROAD_CONTENT_POS: FrozenSet[str] = frozenset({"NOUN", "VERB", "ADJ", "ADV", "PROPN"})
#: Default ``keyphrase_pos`` (noun-final phrases, names included).
DEFAULT_KEYPHRASE_POS = ("nouns", "proper_nouns")
#: Default ``content_pos``.
DEFAULT_CONTENT_POS = ("nouns", "adjectives", "verbs")

Spec = Union[str, Iterable[str], None]


def resolve_pos(spec: Spec, name: str = "pos") -> FrozenSet[str]:
    """Turn a user POS specification into a frozenset of spaCy universal POS tags."""
    if spec is None:
        raise ValueError(f"{name} must name at least one part of speech, e.g. 'nouns' or ['nouns', 'verbs']")
    def _split(text: str):
        # "NOUN,VERB" / "proper nouns, verbs" split on commas; "NOUN VERB" on whitespace
        parts = text.split(",") if "," in text else text.split()
        return [p.strip() for p in parts if p.strip()]

    items: Sequence[str]
    if isinstance(spec, str):
        items = _split(spec)
    else:
        items = []
        for s in spec:
            if not isinstance(s, str):
                raise TypeError(f"{name} entries must be strings, got {s!r}")
            items.extend(_split(s) if "," in s else ([s.strip()] if s.strip() else []))
    out = set()
    for s in items:
        key = s.strip().lower().replace("-", "_").replace(" ", "_")
        tag = POS_ALIASES.get(key) or (s.strip().upper() if s.strip().upper() in UPOS else None)
        if tag is None:
            raise ValueError(f"{name}: unknown part of speech {s!r}. Use spaCy universal POS tags "
                             f"({', '.join(sorted(UPOS))}) or aliases ({', '.join(sorted(POS_ALIASES))}).")
        out.add(tag)
    if not out:
        raise ValueError(f"{name} must name at least one part of speech, e.g. 'nouns' or ['nouns', 'verbs']")
    return frozenset(out)


def check_flag(value, name: str) -> bool:
    """A POS filter switch must be a real bool (guards against the removed string options)."""
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    raise TypeError(
        f"{name} must be True or False (got {value!r}). Switch the filter on with {name}=True and "
        f"say which parts of speech to keep with {name.replace('_filter', '')}=... , e.g. "
        f"{name.replace('_filter', '')}=['nouns', 'adjectives'] (spaCy universal POS tags or aliases).")


# --------------------------------------------------------------------------- #
# Language
# --------------------------------------------------------------------------- #
LANGUAGE_CODES = {"en": "english", "eng": "english", "english": "english",
                  "de": "german", "deu": "german", "ger": "german", "german": "german",
                  "fr": "french", "fra": "french", "fre": "french", "french": "french"}
SPACY_MODELS = {"english": "en_core_web_sm", "german": "de_core_news_sm", "french": "fr_core_news_sm"}


def resolve_language(language: str) -> str:
    """Canonical language name ("english"/"german"/"french") from a name or ISO code.
    Other values are returned unchanged (stop-word lists and a raw spaCy model name still work)."""
    if not isinstance(language, str):
        raise TypeError(f"language must be a string such as 'english', 'german' or 'french', got {language!r}")
    return LANGUAGE_CODES.get(language.strip().lower(), language)


_NLP_CACHE: dict = {}


def load_spacy(language: str, disable=("parser", "ner")):
    """Load (and cache) the spaCy pipeline for ``language`` with a helpful error if it is missing."""
    import spacy
    lang = resolve_language(language)
    model = SPACY_MODELS.get(lang, lang)
    key = (model, tuple(disable))
    nlp = _NLP_CACHE.get(key)
    if nlp is None:
        try:
            nlp = spacy.load(model, disable=list(disable))
        except OSError as e:
            raise OSError(f"spaCy model {model!r} for language={language!r} is not installed. "
                          f"Install it with: python -m spacy download {model}") from e
        _NLP_CACHE[key] = nlp
    return nlp
