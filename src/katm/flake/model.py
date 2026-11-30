"""The FLaKE estimator: one class over the in-memory, document, streaming and
partitioned extractors."""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Union

import numpy as np

from .common import as_embedder, build_candidates, chunk_text_by_words
from .config import PRESETS, FLaKEConfig, make_config
from .core import extract_flake_keyphrases, name_like_phrases, select_facility_location
from .stream import (contextual_embed_streaming, extract_flake_keyphrases_partitioned,
                     extract_flake_keyphrases_streaming)

Corpus = Union[Sequence[str], Callable[[], Iterable]]

# Config options the streaming extractors take over from the config.
_STREAM_SHARED = ("n_keyphrases", "ngram_range", "language", "min_df", "max_df", "chunk_words",
                  "n_per_doc", "idf_power", "remove_common_components", "extra_stop_words",
                  "exclude_phrases", "redundancy_threshold", "relevance", "semantic_weight",
                  "max_exact_flops", "doc_encoder")
# Config options that only the in-memory extractor implements, with the value
# that means "off".
_STREAM_UNSUPPORTED = {"coverage_unit": "document", "objective": "facility", "relevance_weight": 0.0,
                       "doc_fit_power": 0.0, "leave_one_out": False, "substring_dedup": False,
                       "selection": "facility", "candidate_pos_filter": False, "exclude_names": False}


class FLaKE:
    """Facility-Location Keyphrase Extraction: a corpus-level keyphrase set
    whose phrases rank high inside the documents they represent and together
    cover the corpus.

    >>> model = FLaKE(preset="default", n_keyphrases=200).fit(documents)
    >>> model.keyphrases_[:10]

    Args:
        preset: a name from :data:`katm.flake.PRESETS`.
        embedder: an object with ``encode(texts, batch_size=...)`` returning
            L2-normalised vectors, a sentence-transformers model name, or
            ``"model2vec:<name-or-dir>"`` for a static
            (Model2Vec) model, or ``None`` for ``all-MiniLM-L6-v2``. The model is loaded once and
            reused by every ``fit*`` call. ``doc_encoder="transformer"`` and
            ``chunking="tokenizer"`` additionally need the embedder to expose
            ``_model`` (a SentenceTransformer), as :class:`katm.flake.Embedder` does;
            a :class:`katm.flake.StaticEmbedder` supports neither tokenizer chunking
            nor ``doc_encoder="distilled"``.
        **overrides: any :class:`katm.flake.FLaKEConfig` field, applied on top of
            the preset.

    Fitted attributes (set by every ``fit*`` method; the trailing underscore
    follows scikit-learn):

        keyphrases_            phrases in greedy pick order
        gains_                 marginal facility-location gain of each pick
        indices_               column index of each pick in ``candidates_``
        candidates_            the candidate vocabulary
        candidate_embeddings_  (n_candidates, dim) phrase embeddings
        keyphrase_embeddings_  (n_keyphrases, dim) embeddings of the picks
        relevance_             sparse (documents or passages x candidates) graph
        coverage_              share of documents (passages) served by a pick
        timings_               seconds per stage
        info_                  the extractor's full details dict
    """

    def __init__(self, preset: str = "default", embedder=None, **overrides):
        self.preset = preset
        self.config, self._explicit = make_config(preset, **overrides)
        self._embedder_spec = embedder
        self._embedder = None
        self._reset()

    # ------------------------------------------------------------------ state
    def _reset(self):
        self.keyphrases_: List[str] = []
        self.gains_: List[float] = []
        self.indices_: List[int] = []
        self.candidates_: List[str] = []
        self.candidate_embeddings_: Optional[np.ndarray] = None
        self.keyphrase_embeddings_: Optional[np.ndarray] = None
        self.relevance_ = None
        self.coverage_: Optional[float] = None
        self.timings_: Dict[str, float] = {}
        self.info_: Dict[str, Any] = {}

    def _set_result(self, phrases: List[str], info: Dict[str, Any], coverage_key: str) -> "FLaKE":
        self._reset()
        self.keyphrases_ = list(phrases)
        self.info_ = info
        if info:
            self.indices_ = list(info["indices"])
            self.gains_ = list(info["gains"])
            self.candidates_ = list(info["candidates"])
            self.candidate_embeddings_ = info["candidate_embeddings"]
            self.keyphrase_embeddings_ = np.asarray(info["candidate_embeddings"])[self.indices_]
            self.relevance_ = info["relevance"]
            self.coverage_ = info.get(coverage_key)
            self.timings_ = dict(info.get("timings", {}))
        return self

    def _get_embedder(self):
        if self._embedder is None:
            self._embedder = as_embedder(self._embedder_spec)
        return self._embedder

    def set_params(self, **overrides) -> "FLaKE":
        """Change options in place (the loaded embedder is kept)."""
        unknown = set(overrides) - set(self.config.to_dict())
        if unknown:
            raise TypeError(f"unknown FLaKE option(s): {sorted(unknown)}")
        self.config = self.config.replace(**overrides)
        self._explicit = self._explicit | frozenset(overrides)
        return self

    def __repr__(self) -> str:
        n = len(self.keyphrases_)
        return f"FLaKE(preset={self.preset!r}, n_keyphrases={self.config.n_keyphrases}, fitted={n} phrases)"

    # --------------------------------------------------------------- in-memory
    def fit(self, documents: Sequence[str]) -> "FLaKE":
        """Select keyphrases for a collection that fits in memory."""
        cfg = self.config
        documents = list(documents)
        kwargs = cfg.to_dict()
        kwargs.pop("exclude_names")
        if cfg.exclude_names:
            cands, _ = build_candidates(documents, cfg.ngram_range, cfg.language, cfg.min_df, cfg.max_df,
                                        cfg.candidate_pos_filter, cfg.exclude_abstract_suffixes,
                                        contiguous=cfg.contiguous_ngrams,
                                        extra_stop_words=cfg.extra_stop_words, pos=cfg.candidate_pos)
            drop = name_like_phrases(documents, cands)
            kwargs["exclude_phrases"] = sorted(drop | set(cfg.exclude_phrases or ()))
        phrases, info = extract_flake_keyphrases(documents, self._get_embedder(), return_details=True, **kwargs)
        return self._set_result(phrases, info, "doc_coverage")

    def fit_document(self, text: str) -> "FLaKE":
        """Select keyphrases for ONE document. The text is cut into
        ``chunk_words``-word chunks, which play the role of FLaKE's documents.
        Use ``preset="document"`` (or ``"document_words"`` for single words);
        the default preset fails on a single document (it picks words that
        occur in every chunk)."""
        if not text.strip():
            return self._set_result([], {}, "doc_coverage")
        return self.fit(chunk_text_by_words(text, self.config.chunk_words))

    # --------------------------------------------------------------- streaming
    def _stream_kwargs(self, stream_options: Dict[str, Any]) -> Dict[str, Any]:
        cfg = self.config
        bad = [k for k, off in _STREAM_UNSUPPORTED.items() if getattr(cfg, k) != off]
        if cfg.doc_encoder == "distilled":
            bad.append("doc_encoder='distilled'")
        if bad:
            raise NotImplementedError(
                f"streaming FLaKE does not support: {', '.join(bad)}. Use fit() for these options.")
        kwargs = {k: getattr(cfg, k) for k in _STREAM_SHARED}
        # streaming defaults to FAISS-aware "auto" unless the backend was set explicitly
        kwargs["dense_backend"] = cfg.dense_backend if "dense_backend" in self._explicit else "auto"
        kwargs["batch_size"] = 256
        kwargs.update(stream_options)
        return kwargs

    def fit_stream(self, corpus: Corpus, **stream_options) -> "FLaKE":
        """Select keyphrases from a corpus read as a stream and never held in
        memory. ``corpus`` is a list of texts or a zero-argument callable
        returning a fresh iterator of texts or ``(id, text)`` pairs (it is
        read three times); see :func:`katm.flake.iter_text_files` and
        :func:`katm.flake.iter_parquet_texts`.

        Candidates are always contiguous n-grams, and ``min_df`` / ``max_df``
        count passages of ``segment_words`` words (default 500). The config's
        values are used as-is, so start from ``preset="prose"`` for books.
        ``stream_options`` go to :func:`katm.flake.extract_flake_keyphrases_streaming`
        (``segment_words``, ``shard_size``, ``n_jobs``, ``mp_context``,
        ``max_counter_items``, ``oversample``, ``ef_search``, ``verbose``, ...).
        """
        phrases, info = extract_flake_keyphrases_streaming(
            corpus, self._get_embedder(), return_details=True, **self._stream_kwargs(stream_options))
        return self._set_result(phrases, info, "passage_coverage")

    def fit_partitioned(self, parts: Sequence[Corpus], save_dir: Optional[str] = None,
                        part_names: Optional[Sequence[str]] = None, **stream_options) -> "FLaKE":
        """Run the streaming extractor on each part separately, then make ONE
        global selection. With ``save_dir`` each part's graph is saved and
        re-used on restart. ``min_df`` / ``max_df`` / idf are per part."""
        kwargs = self._stream_kwargs(stream_options)
        k = kwargs.pop("n_keyphrases")
        rt = kwargs.pop("redundancy_threshold")
        phrases, info = extract_flake_keyphrases_partitioned(
            parts, self._get_embedder(), n_keyphrases=k, save_dir=save_dir, part_names=part_names,
            redundancy_threshold=rt, return_details=True, **kwargs)
        return self._set_result(phrases, info, "passage_coverage")

    # ---------------------------------------------------------------- helpers
    def reselect(self, n_keyphrases: int, **selection_options) -> List[str]:
        """Re-run only the selection step on the stored relevance graph, e.g.
        to try another budget without recomputing embeddings. Does not change
        the fitted attributes. ``selection_options`` override ``objective``,
        ``relevance_weight``, ``redundancy_threshold`` and ``substring_dedup``."""
        if self.relevance_ is None:
            raise RuntimeError("fit the model first")
        cfg = self.config.replace(**selection_options)
        if cfg.coverage_unit != "document" or cfg.selection != "facility":
            raise NotImplementedError("reselect supports coverage_unit='document', selection='facility'")
        idx, _ = select_facility_location(
            self.relevance_, n_keyphrases, cfg.objective, cfg.relevance_weight, self.candidate_embeddings_,
            cfg.redundancy_threshold, candidate_names=self.candidates_ if cfg.substring_dedup else None)
        return [self.candidates_[i] for i in idx]

    def contextual_embeddings(self, corpus: Corpus, max_occurrences: int = 20, seed: int = 0,
                              batch_size: int = 64):
        """Embed each selected phrase from its actual occurrences in the
        corpus (the containing sentences, reservoir-sampled over the whole
        stream and averaged) instead of the bare phrase string. One pass over
        ``corpus``. Returns ``(embeddings, info)``."""
        if not self.keyphrases_:
            raise RuntimeError("fit the model first")
        return contextual_embed_streaming(self.keyphrases_, corpus, self._get_embedder(),
                                          max_occurrences, seed, batch_size)

    def score_documents(self) -> np.ndarray:
        """Per-document (passage) best relevance to any selected phrase, i.e.
        how well the selection serves each document. 0 = unserved."""
        if self.relevance_ is None or not self.indices_:
            raise RuntimeError("fit the model first")
        return np.asarray(self.relevance_[:, self.indices_].max(axis=1).todense()).ravel()
