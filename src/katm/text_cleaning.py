"""Remove non-words (junk tokens) from the documents before extraction.

Corpora scraped from books, forums or OCR contain tokens that are not words of the
corpus language: dialect spellings ("dat", "wuz"), transliterations, foreign phrases,
archaic forms ("thou", "hath"), OCR debris, and names or coinages that occur in one
document only. Left in, they become anchors and topic words ("dat dey den", "und der die").

``clean_nonwords`` keeps a token only if ALL of these hold:

  1. it, or its lemma / a regular inflection of it, is a word of the language's lexicon
     (WordNet + the system word lists + the language's stop words, plus ``lexicon``);
  2. it occurs in at least ``min_docs`` distinct documents, counting its simple plural /
     -es forms together (a token confined to one document is a typo, a one-book name or
     a coinage, not shared vocabulary); stop words are exempt;
  3. it is not a known archaic form (``thou thee hath`` ...) or a function word of another
     language (German/French/Dutch/Italian/Spanish stop words, e.g. "und", "der", "est"),
     except that a foreign stop word that is also an English stop word or WordNet word
     ("die", "was", "a") is kept;
  4. it is not in ``drop``; tokens in ``keep`` always pass.

Removed tokens are replaced by a comma, not deleted, so that no phrase can span the gap
and chunk/sentence alignment is unchanged.

English is built in. For another language pass its word list as ``lexicon``
(an iterable of words, or a path to a text file with one word per line).
"""
from __future__ import annotations

import collections
import os
import re
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple, Union

# Letters (any script) with optional internal apostrophes: don't, o'clock, l'homme
_TOKEN = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*", re.UNICODE)

#: English archaic forms that WordNet and word lists contain but a modern corpus
#: should not contribute topic words from ("ought" is a modern modal and is NOT here).
ARCHAIC_EN: FrozenSet[str] = frozenset(
    "thou thee thy thine thyself ye hath doth dost didst hast wilt shalt art ere nay yea verily "
    "quoth methinks wherefore whence hither thither yon yonder wot".split())

#: Extra tokens (dialect / OCR debris of English folktale and fiction corpora) that sit in
#: some lexicons although no modern text uses them as words.
_DIALECT_EN: FrozenSet[str] = frozenset("dey dis dat dese sayd waye owre olde".split())

_FOREIGN_STOP_LANGS = ("german", "french", "dutch", "italian", "spanish")
_LEXICON_FILES = ("/usr/share/dict/words", "/usr/share/dict/web2", "/usr/share/dict/web2a")

_cache: Dict[str, object] = {}


def _wordnet_lemmas() -> Set[str]:
    try:
        from nltk.corpus import wordnet as wn
        return {l.lower() for s in wn.all_synsets() for l in s.lemma_names() if "_" not in l}
    except (ImportError, LookupError, OSError):
        return set()


def _nltk_stopwords(lang: str) -> Set[str]:
    try:
        from nltk.corpus import stopwords
        return {w.lower() for w in stopwords.words(lang)}
    except (ImportError, LookupError, OSError):
        return set()


def _read_wordlist(spec) -> Set[str]:
    if spec is None:
        return set()
    if isinstance(spec, (str, os.PathLike)):
        with open(spec, encoding="utf-8", errors="ignore") as fh:
            return {x.strip().lower() for x in fh if x.strip()}
    return {str(w).strip().lower() for w in spec if str(w).strip()}


def english_lexicon() -> Tuple[Set[str], Set[str], Set[str]]:
    """(words, wordnet_lemmas, foreign_function_words) for English; built once per process."""
    if "en" not in _cache:
        lemmas = _wordnet_lemmas()
        stop = _nltk_stopwords("english")
        words = set(lemmas) | stop
        for f in _LEXICON_FILES:
            if os.path.exists(f):
                words |= _read_wordlist(f)
        foreign: Set[str] = set()
        for lang in _FOREIGN_STOP_LANGS:
            foreign |= _nltk_stopwords(lang)
        foreign = (foreign - _nltk_stopwords("english")) - lemmas
        _cache["en"] = (words, lemmas, foreign)
        _cache["en_stop"] = stop
    return _cache["en"]  # type: ignore[return-value]


def _lemmatizer():
    if "lem" not in _cache:
        try:
            from nltk.stem import WordNetLemmatizer
            lem = WordNetLemmatizer()
            lem.lemmatize("dogs", "n")          # forces the WordNet data to load (LookupError if absent)
            _cache["lem"] = lem
        except (ImportError, LookupError, OSError):
            _cache["lem"] = None
    return _cache["lem"]


_CONTRACTION_TAIL = frozenset({"s", "t", "ll", "re", "ve", "d", "m"})


def _is_wordnet_form(w: str, lemmas: Set[str]) -> bool:
    """True if ``w`` is a WordNet lemma or an inflection of one ("met" -> "meet")."""
    if w in lemmas:
        return True
    lem = _lemmatizer()
    if lem is None:
        return False
    for pos in "nvar":
        base = lem.lemmatize(w, pos)
        if base != w and len(base) >= 3 and base in lemmas:     # ("der", "a") -> "d" is not an inflection
            return True
    return False


def _is_word(w: str, lex: Set[str], english: bool) -> bool:
    if w in lex:
        return True
    parts = re.split(r"['\u2019]", w)
    if len(parts) == 2 and parts[1] in _CONTRACTION_TAIL and parts[0] in lex:   # can't, she'll, they're
        return True
    base = w
    for suf in ("'s", "’s", "'", "’"):
        if base.endswith(suf):
            base = base[: -len(suf)]
            break
    if base in lex:
        return True
    if english:
        lem = _lemmatizer()
        if lem is not None:
            for pos in "nvar":
                if lem.lemmatize(base, pos) in lex:
                    return True
        return any(base.endswith(s) and base[: -len(s)] in lex
                   for s in ("ly", "ness", "ing", "ed", "er", "es", "s", "d"))
    return False


def clean_documents(documents: Sequence[str], language: str = "english", min_docs: int = 2,
                    keep: Iterable[str] = (), drop: Iterable[str] = (), lexicon=None,
                    ) -> Tuple[List[str], dict]:
    """Return (cleaned documents, report). See the module docstring for the rules.

    ``report`` has: n_types, n_removed_types, n_notword_types, n_rare_types,
    token_share_removed, removed (Counter of the removed tokens), min_docs."""
    docs = list(documents)
    english = language in ("english", "en")
    extra = _read_wordlist(lexicon)
    if english:
        words, _lemmas, foreign = english_lexicon()
        # a "foreign" function word that is an inflected English word ("met", "had") stays
        foreign = {w for w in foreign if not _is_wordnet_form(w, _lemmas)}
        if not words and not extra:
            raise RuntimeError(
                "nonword_filter needs an English word list: install NLTK's data "
                "(python -m nltk.downloader wordnet stopwords) or pass nonword_lexicon=...")
        lex = words | extra
        archaic = ARCHAIC_EN | _DIALECT_EN
    else:
        if not extra:
            raise ValueError(
                f"nonword_filter has no built-in word list for language={language!r}; pass the "
                "language's words as nonword_lexicon (an iterable, or a path to a one-word-per-line file)")
        lex, foreign, archaic = extra, set(), set()
    keep_s = {w.lower() for w in keep}
    drop_s = {w.lower() for w in drop}
    n_docs = len(docs)
    need = max(1, min(int(min_docs), n_docs))

    stop_en = _cache.get("en_stop", set()) if english else set()
    in_docs: Dict[str, Set[int]] = collections.defaultdict(set)
    counts: collections.Counter = collections.Counter()
    for i, t in enumerate(docs):
        toks = [m.lower() for m in _TOKEN.findall(t)]
        counts.update(toks)
        for w in set(toks):
            in_docs[w].add(i)

    def docs_of(w: str) -> int:
        d = set(in_docs[w])
        for v in (w + "s", w + "es", w[:-1] if w.endswith("s") else None, w[:-2] if w.endswith("es") else None):
            if v and v in in_docs:
                d |= in_docs[v]
        return len(d)

    verdict: Dict[str, str] = {}
    for w in list(in_docs):
        if w in keep_s:
            verdict[w] = "ok"
        elif w in drop_s or w in archaic or w in foreign:
            verdict[w] = "notword"
        elif not _is_word(w, lex, english):
            verdict[w] = "notword"
        elif w not in stop_en and docs_of(w) < need:
            verdict[w] = "rare"
        else:
            verdict[w] = "ok"

    def rep(m):
        return m.group(0) if verdict[m.group(0).lower()] == "ok" else ","
    cleaned = [_TOKEN.sub(rep, t) for t in docs]

    removed = collections.Counter({w: counts[w] for w, v in verdict.items() if v != "ok"})
    total = sum(counts.values())
    report = dict(n_types=len(verdict), n_removed_types=len(removed),
                  n_notword_types=sum(v == "notword" for v in verdict.values()),
                  n_rare_types=sum(v == "rare" for v in verdict.values()),
                  token_share_removed=(sum(removed.values()) / total) if total else 0.0,
                  removed=removed, min_docs=need)
    return cleaned, report
