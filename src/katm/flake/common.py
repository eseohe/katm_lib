"""Shared building blocks for FLaKE: embedder wrapper, stopwords, chunkers and
candidate generation.

The candidate step (document-frequency gate, optional noun-final POS filter)
follows the conventions of KATM's global keyphrase mode, so FLaKE candidates
are directly comparable with KATM's.
"""
from __future__ import annotations

import re
from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np


# --------------------------------------------------------------------------- #
# NLTK resources (lazy)
# --------------------------------------------------------------------------- #
def _ensure_nltk(resource: str, package: str) -> None:
    import nltk
    try:
        nltk.data.find(resource)
    except LookupError:
        nltk.download(package, quiet=True)


# --------------------------------------------------------------------------- #
# Stopwords (port of keyphrase_anchored_tm.utils._stopwords_for)
# --------------------------------------------------------------------------- #
_EXTRA_STOP_DE = {  # copied verbatim from keyphrase_anchored_tm/utils.py
    "wissenschaftlich",
    "the", "and", "of", "is", "was", "are", "were", "to", "in", "on", "at",
    "for", "with", "as", "by", "from", "or", "but", "not", "be", "this",
    "that", "it", "he", "she", "they", "you", "we",
    "le", "la", "les", "de", "et", "un", "une", "des", "est", "que", "qui",
}


def stopwords_for(language: str) -> set:
    """NLTK stopwords; German/French additionally merge spaCy's lists when
    the spaCy model is installed (same policy as KATM)."""
    import nltk
    _ensure_nltk("corpora/stopwords", "stopwords")
    lang_map = {"english": "english", "german": "german", "french": "french"}
    stop = set(nltk.corpus.stopwords.words(lang_map.get(language, language)))
    if language in ("german", "french"):
        try:
            import spacy
            name = "de_core_news_sm" if language == "german" else "fr_core_news_sm"
            stop |= spacy.load(name).Defaults.stop_words
        except Exception:
            pass
        if language == "german":
            stop |= _EXTRA_STOP_DE
    return stop


def stop_words_arg(language: str):
    """The ``stop_words=`` value KATM passes to CountVectorizer."""
    return "english" if language == "english" else list(stopwords_for(language))


# --------------------------------------------------------------------------- #
# Optional POS-headed candidate restriction (same implementation as utils.build_pos_vocab)
# --------------------------------------------------------------------------- #
_GERMAN_ABSTRACT_SUFFIXES = ("ung", "heit", "keit", "nis", "schaft", "tum")


def _ends_in_abstract_suffix(word: str) -> bool:
    w = word.lower()
    return any(w.endswith(suf) and len(w) > len(suf) + 2 for suf in _GERMAN_ABSTRACT_SUFFIXES)


def build_pos_vocab(documents: Sequence[str], language: str, ngram_range: Tuple[int, int],
                    pos=("nouns", "proper_nouns"), exclude_abstract_suffixes: bool = False) -> set:
    """n-grams whose head (last token) has a part of speech in ``pos`` (spaCy universal POS tags
    or aliases such as ``"nouns"``; see :mod:`katm.pos_filter`) and that contain no stop/punct/
    non-alpha tokens. Same implementation as KATM's keyphrase filter. Needs spaCy plus the
    language model (en_core_web_sm / de_core_news_sm / fr_core_news_sm)."""
    from ..pos_filter import load_spacy, resolve_language, resolve_pos
    language = resolve_language(language)
    allowed = resolve_pos(pos, "candidate_pos")
    nlp = load_spacy(language, ("ner", "parser"))
    longest = max((len(d) for d in documents), default=0)
    if longest >= nlp.max_length:
        nlp.max_length = longest + 1
    n_min, n_max = ngram_range
    drop_suffixes = exclude_abstract_suffixes and language == "german"
    vocab = set()
    for doc in nlp.pipe(documents, batch_size=64, n_process=1):
        tokens = [t for t in doc if not t.is_space]
        n = len(tokens)
        for i in range(n):
            for length in range(n_min, n_max + 1):
                j = i + length
                if j > n:
                    break
                span = tokens[i:j]
                last = span[-1]
                if last.pos_ not in allowed:
                    continue
                if any(t.is_stop or t.is_punct or not t.is_alpha for t in span):
                    continue
                if drop_suffixes and _ends_in_abstract_suffix(last.text):
                    continue
                vocab.add(" ".join(t.text.lower() for t in span))
    return vocab


def build_noun_final_vocab(documents, language, ngram_range, exclude_abstract_suffixes=False) -> set:
    """Noun-final candidates: :func:`build_pos_vocab` with the default POS set (nouns, proper nouns)."""
    return build_pos_vocab(documents, language, ngram_range, ("nouns", "proper_nouns"), exclude_abstract_suffixes)


# --------------------------------------------------------------------------- #
# Embedding
# --------------------------------------------------------------------------- #
class Embedder:
    """Thin SentenceTransformer wrapper returning L2-normalised float32 vectors
    (same contract as keyphrase_anchored_tm.embedding.SentenceEmbedder, so a
    KATM SentenceEmbedder instance can be passed anywhere an Embedder is
    expected)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", device: Optional[str] = None):
        from sentence_transformers import SentenceTransformer
        if device is None:
            try:
                import torch
                device = "cuda" if torch.cuda.is_available() else (
                    "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
            except Exception:
                device = "cpu"
        self.model_name = model_name
        self.device = device
        self._model = SentenceTransformer(model_name, device=device)

    def encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._model.get_sentence_embedding_dimension()), dtype=np.float32)
        return self._model.encode(list(texts), batch_size=batch_size, show_progress_bar=False,
                                  convert_to_numpy=True, normalize_embeddings=True)


class StaticEmbedder:
    """Embedder for *static* embedding models (Model2Vec, e.g.
    ``minishlab/potion-base-8M`` / ``potion-multilingual-128M``, or a model you
    distilled yourself with ``model2vec.distill`` and saved to a directory).

    A static model is a token-embedding lookup table: no transformer forward
    pass, so it runs on CPU at thousands of texts per second. Same contract as
    :class:`Embedder` (``encode(texts, batch_size)`` -> L2-normalised float32).

    Limits: there is no sentence-transformers object behind it, so
    ``chunking="tokenizer"`` is unavailable (use the default word chunking).
    ``doc_encoder="composed"`` (the default) and ``doc_encoder="transformer"``
    with word chunking both work; with a static model the "transformer" path is
    simply a cheap dense chunk encoder.
    """

    def __init__(self, model_name: str = "minishlab/potion-base-8M", **kwargs):
        try:
            from model2vec import StaticModel
        except ImportError as e:
            raise ImportError(
                "static embeddings need the 'model2vec' package: pip install model2vec "
                "(or pip install 'katm[static]')") from e
        self.model_name = model_name
        self.device = "cpu"
        self._static = StaticModel.from_pretrained(model_name, **kwargs)
        self._model = None   # no SentenceTransformer behind a static model

    def encode(self, texts: List[str], batch_size: int = 1024) -> np.ndarray:
        if not len(texts):
            return np.zeros((0, self.dim), dtype=np.float32)
        E = np.asarray(self._static.encode(list(texts), batch_size=max(int(batch_size), 1024)), dtype=np.float32)
        return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)

    @property
    def dim(self) -> int:
        return int(self._static.dim)


STATIC_PREFIXES = ("model2vec:", "static:")


def is_static_spec(spec) -> bool:
    """True for ``"model2vec:<name-or-dir>"`` / ``"static:<name-or-dir>"``."""
    return isinstance(spec, str) and spec.lower().startswith(STATIC_PREFIXES)


def as_embedder(embedder: Union[None, str, "Embedder"]) -> "Embedder":
    """Resolve an embedder spec.

    * ``None``                      -> ``Embedder()`` (all-MiniLM-L6-v2)
    * ``"all-MiniLM-L6-v2"`` ...     -> full sentence-transformers model
    * ``"model2vec:minishlab/potion-base-8M"`` (or ``"static:..."``, or a
      ``"static:/path/to/distilled_dir"``) -> :class:`StaticEmbedder`
    * any object with ``encode(texts, batch_size)`` -> returned as is
    """
    if embedder is None:
        return Embedder()
    if isinstance(embedder, str):
        if is_static_spec(embedder):
            return StaticEmbedder(embedder.split(":", 1)[1])
        return Embedder(embedder)
    return embedder


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #
def chunk_text_for_embedding(text: str, tokenizer, max_tokens: int) -> List[str]:
    """Sentence-packed chunks that each fit in ``max_tokens`` of the embedding
    model's own tokenizer (verbatim port of KATM's _chunk_text_for_embedding).
    A text that already fits is returned unchanged as a single chunk."""
    import nltk
    n_tokens = len(tokenizer.encode(text, add_special_tokens=True, truncation=False))
    if n_tokens <= max_tokens:
        return [text]
    _ensure_nltk("tokenizers/punkt_tab", "punkt_tab")
    sentences = nltk.sent_tokenize(text)
    if not sentences:
        return [text]
    chunks: List[str] = []
    current: List[str] = []
    current_len = 0
    for sent in sentences:
        sent_len = len(tokenizer.encode(sent, add_special_tokens=False, truncation=False))
        if sent_len > max_tokens:
            if current:
                chunks.append(" ".join(current))
                current, current_len = [], 0
            ids = tokenizer.encode(sent, add_special_tokens=False, truncation=False)
            for i in range(0, len(ids), max_tokens):
                chunks.append(tokenizer.decode(ids[i:i + max_tokens]))
            continue
        if current and current_len + sent_len + 2 > max_tokens:
            chunks.append(" ".join(current))
            current, current_len = [], 0
        current.append(sent)
        current_len += sent_len
    if current:
        chunks.append(" ".join(current))
    return chunks if chunks else [text]


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n{2,}")


def chunk_text_by_words(text: str, max_words: int = 150) -> List[str]:
    """Cheap tokenizer-free chunker: packs regex-split sentences up to
    ``max_words`` whitespace words. ~100x faster than tokenizer-based packing
    on long corpora; used by FLaKE's fast path. Never returns an empty list."""
    words = text.split()
    if len(words) <= max_words:
        return [text]
    chunks, cur, n = [], [], 0
    for sent in _SENT_SPLIT.split(text):
        sw = sent.split()
        if not sw:
            continue
        if len(sw) > max_words:  # pathological run-on: hard split
            if cur:
                chunks.append(" ".join(cur)); cur, n = [], 0
            for i in range(0, len(sw), max_words):
                chunks.append(" ".join(sw[i:i + max_words]))
            continue
        if cur and n + len(sw) > max_words:
            chunks.append(" ".join(cur)); cur, n = [], 0
        cur.extend(sw); n += len(sw)
    if cur:
        chunks.append(" ".join(cur))
    return chunks or [text]


def chunk_corpus(documents: Sequence[str], chunker: Callable[[str], List[str]]):
    """Returns (all_chunks, chunk_doc_index, doc_chunk_starts)."""
    all_chunks: List[str] = []
    owner: List[int] = []
    starts = np.zeros(len(documents), dtype=np.int64)
    for d, doc in enumerate(documents):
        starts[d] = len(all_chunks)
        cs = chunker(doc)
        all_chunks.extend(cs)
        owner.extend([d] * len(cs))
    return all_chunks, np.asarray(owner, dtype=np.int64), starts


# --------------------------------------------------------------------------- #
# Candidate generation (identical to KATM global mode)
# --------------------------------------------------------------------------- #
TOKEN_PATTERN = r"(?u)\b[a-zA-Z][a-zA-Z\-]+\b"


# Early-modern / archaic function words (common in 19th-c. fiction dialogue and
# scripture quotations); opt-in via extra_stop_words=ARCHAIC_STOPWORDS.
ARCHAIC_STOPWORDS = frozenset("""thou thee thy thine ye hath doth dost hast art wilt shalt wert
art thyself mayst canst didst wouldst shouldst couldst ere oft nay yea aye""".split())

_BOUNDARY = re.compile(r"[.,;:!?()\[\]{}\"\u201c\u201d\u2018\u2014\u2013_*]+|\s-\s|--")
_WORD = re.compile(r"[a-z][a-z'\u2019\-]*")
# Unicode letters (German umlauts / sharp s, French accents, ...). The ASCII patterns above split "geschäft" into
# "gesch" + "ft"; they are kept for language="english" so English results are unchanged.
_WORD_UNI = re.compile(r"[^\W\d_][^\W\d_'\u2019\-]*")
TOKEN_PATTERN_UNI = r"(?u)\b[^\W\d_][^\W\d_\-]+\b"


def token_pattern_for(language: str) -> str:
    return TOKEN_PATTERN if language == "english" else TOKEN_PATTERN_UNI


class ContiguousNgramAnalyzer:
    """n-grams that are contiguous in the ORIGINAL text.

    sklearn's ``CountVectorizer(stop_words=...)`` removes stop words *before*
    forming n-grams, so "I think he meant" yields the pseudo-bigram
    "think meant" and "love, love" yields "love love". Here the text is split
    at punctuation, stop words and contraction fragments ("don't", "I'll"),
    and n-grams are formed only inside the remaining runs (RAKE-style
    candidate generation)."""

    def __init__(self, stop_words, ngram_range=(1, 2), allowed=None, unicode_words=False):
        self.stop = frozenset(stop_words)
        self.word_re = _WORD_UNI if unicode_words else _WORD
        self.ngram_range = ngram_range
        # optional whitelist: words outside it act as boundaries (used by the
        # streaming vocabulary pass to skip n-grams containing rare words)
        self.allowed = allowed

    def __call__(self, text: str) -> List[str]:
        lo, hi = self.ngram_range
        out = []
        for piece in _BOUNDARY.split(text.lower()):
            run = []
            for w in self.word_re.findall(piece) + [None]:
                if (w is None or w in self.stop or "'" in w or "\u2019" in w or len(w) < 2
                        or (self.allowed is not None and w.strip("-") not in self.allowed)):
                    for n in range(lo, hi + 1):
                        for i in range(len(run) - n + 1):
                            out.append(" ".join(run[i:i + n]))
                    run = []
                else:
                    run.append(w.strip("-"))
        return out


def build_candidates(documents: Sequence[str], ngram_range: Tuple[int, int] = (1, 2),
                     language: str = "english", min_df: int = 2, max_df: float = 0.4,
                     pos_filter: bool = False, exclude_abstract_suffixes: bool = False,
                     contiguous: bool = False, extra_stop_words=None, pos=("nouns", "proper_nouns")):
    """Corpus-wide candidate vocabulary with KATM's document-frequency gate.

    ``pos_filter=True`` keeps only candidates whose head (last token) has a part of speech in
    ``pos`` (spaCy universal POS tags or aliases like ``"nouns"``; needs the spaCy model of
    ``language``). It applies to the contiguous analyzer too.

    ``contiguous=True`` (opt-in) uses ContiguousNgramAnalyzer - no n-grams
    across removed stop words / punctuation. ``extra_stop_words`` adds to the
    language's stop list (e.g. ARCHAIC_STOPWORDS). Defaults reproduce KATM.

    Returns ``(candidates, vectorizer)``; the vectorizer is fitted and can
    ``.transform`` documents *or chunks* into the same column space.
    ``([], None)`` if nothing survives.
    """
    from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
    from ..pos_filter import resolve_language
    language = resolve_language(language)
    n_docs = len(documents)
    min_df = max(1, min_df) if min_df else 1
    max_df = max_df if max_df else 1.0
    min_df = min(min_df, n_docs)

    if contiguous:
        base = set(ENGLISH_STOP_WORDS) if language == "english" else set(stopwords_for(language))
        stop = base | set(extra_stop_words or ())
        an = ContiguousNgramAnalyzer(stop, ngram_range, unicode_words=(language != "english"))
        cv = CountVectorizer(analyzer=an, min_df=min_df, max_df=max_df)
        try:
            cv.fit(documents)
        except ValueError:
            return [], None
        cands = list(cv.get_feature_names_out())
        if pos_filter:
            allowed_vocab = build_pos_vocab(documents, language, ngram_range, pos, exclude_abstract_suffixes)
            cands = [x for x in cands if x in allowed_vocab]
            if not cands:
                return [], None
        frozen = CountVectorizer(analyzer=an, vocabulary=cands)
        frozen.fit(documents[:1])
        return cands, frozen

    if pos_filter:
        vocab = build_pos_vocab(documents, language, ngram_range, pos, exclude_abstract_suffixes)
        if not vocab:
            return [], None
        cv = CountVectorizer(vocabulary=sorted(vocab), ngram_range=ngram_range,
                             token_pattern=r"(?u)\b\w+\b")
        counts = cv.fit_transform(documents)
        doc_freq = np.asarray((counts > 0).sum(axis=0)).ravel()
        keep = (doc_freq >= min_df) & (doc_freq <= max_df * n_docs)
        kept = [w for w, k in zip(cv.get_feature_names_out(), keep) if k]
        if not kept:
            return [], None
        cv = CountVectorizer(vocabulary=kept, ngram_range=ngram_range, token_pattern=r"(?u)\b\w+\b")
        cv.fit(documents[:1])
        return kept, cv

    sw = stop_words_arg(language)
    if extra_stop_words:
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as _E
        sw = sorted((set(_E) if sw == "english" else set(sw)) | set(extra_stop_words))
    cv = CountVectorizer(ngram_range=ngram_range, stop_words=sw,
                         min_df=min_df, max_df=max_df, token_pattern=token_pattern_for(language))
    try:
        cv.fit(documents)
    except ValueError:
        return [], None
    cands = list(cv.get_feature_names_out())
    # Freeze the vocabulary so .transform on chunks keeps the same columns.
    frozen = CountVectorizer(vocabulary=cands, ngram_range=ngram_range,
                             stop_words=sw, token_pattern=token_pattern_for(language))
    frozen.fit(documents[:1])
    return cands, frozen
