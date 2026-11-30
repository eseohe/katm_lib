"""FLaKE configuration and presets.

``FLaKEConfig`` holds every in-memory FLaKE option in one validated object.
``PRESETS`` maps a preset name to the overrides that define it; the numbers
behind each preset are in the README ("Presets").
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Any, Dict, Optional, Sequence, Tuple

from .common import ARCHAIC_STOPWORDS


@dataclass
class FLaKEConfig:
    """All options of the in-memory extractor, with the library defaults.

    The defaults are the "fast" configuration: composed chunk vectors,
    occurrence relevance, idf_power=1, facility-location selection.
    """

    # budget and candidates
    n_keyphrases: int = 500
    ngram_range: Tuple[int, int] = (1, 2)
    language: str = "english"
    min_df: int = 2
    max_df: float = 0.4
    contiguous_ngrams: bool = False
    extra_stop_words: Optional[Sequence[str]] = None
    exclude_phrases: Optional[Sequence[str]] = None
    exclude_names: bool = False
    candidate_pos_filter: bool = False     # keep only candidates whose head POS is in candidate_pos
    candidate_pos: Sequence[str] = ("nouns", "proper_nouns")   # spaCy universal POS tags or aliases
    exclude_abstract_suffixes: bool = False

    # chunk vectors and relevance graph
    doc_encoder: str = "composed"          # "composed" | "transformer" | "distilled"
    relevance: str = "occurrence"          # "occurrence" | "dense" | "hybrid"
    n_per_doc: Optional[int] = 10
    chunking: str = "words"                # "words" | "tokenizer"
    chunk_words: int = 150
    remove_common_components: int = 1
    idf_power: float = 1.0
    semantic_weight: float = 0.7
    leave_one_out: bool = False
    batch_size: int = 32

    # semantic search backend (relevance="dense"/"hybrid")
    dense_backend: str = "exact"           # "exact" | "faiss-flat" | "faiss-hnsw" | "faiss-ivf" | "auto"
    max_exact_flops: float = 2e13

    # selection
    selection: str = "facility"            # "facility" | "pool_dedup" (experimental)
    objective: str = "facility"            # "facility" | "concave"
    relevance_weight: float = 0.0
    redundancy_threshold: Optional[float] = None
    substring_dedup: bool = False
    coverage_unit: str = "document"        # "document" | "theme"
    n_themes: Optional[int] = None
    theme_contrast: bool = True
    theme_weighting: str = "sqrt"          # "sqrt" | "equal" | "size"
    seed: int = 0

    # single-collection fit (see the "document" preset)
    doc_fit_power: float = 0.0
    doc_fit_sample: int = 64

    # experimental: doc_encoder="distilled"
    sample_frac: float = 0.1
    min_sample: int = 500
    ridge_alpha: float = 1.0

    # experimental: selection="pool_dedup"
    anchor_min_df: int = 2
    anchor_max_df_ratio: float = 0.4
    anchor_dedup_threshold: float = 0.85

    def __post_init__(self):
        self.ngram_range = tuple(self.ngram_range)
        from ..pos_filter import check_flag, resolve_language, resolve_pos
        self.language = resolve_language(self.language)
        self.candidate_pos_filter = check_flag(self.candidate_pos_filter, "candidate_pos_filter")
        self.candidate_pos = tuple(sorted(resolve_pos(self.candidate_pos, "candidate_pos")))
        _choice("doc_encoder", self.doc_encoder, ("composed", "transformer", "distilled"))
        _choice("relevance", self.relevance, ("occurrence", "dense", "hybrid"))
        _choice("chunking", self.chunking, ("words", "tokenizer"))
        _choice("coverage_unit", self.coverage_unit, ("document", "theme"))
        _choice("selection", self.selection, ("facility", "pool_dedup"))
        _choice("objective", self.objective, ("facility", "concave"))
        _choice("theme_weighting", self.theme_weighting, ("sqrt", "equal", "size"))
        _choice("dense_backend", self.dense_backend,
                ("auto", "exact", "faiss-flat", "faiss-hnsw", "faiss-ivf"))
        if self.n_keyphrases < 0:
            raise ValueError("n_keyphrases must be >= 0")
        if len(self.ngram_range) != 2 or not 1 <= self.ngram_range[0] <= self.ngram_range[1]:
            raise ValueError("ngram_range must be (min_n, max_n) with 1 <= min_n <= max_n")
        if self.selection == "pool_dedup" and self.coverage_unit != "document":
            raise ValueError("selection='pool_dedup' only supports coverage_unit='document'")

    def replace(self, **overrides) -> "FLaKEConfig":
        return replace(self, **overrides)

    def to_dict(self) -> Dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


def _choice(name: str, value: str, allowed: Sequence[str]) -> None:
    if value not in allowed:
        raise ValueError(f"{name} must be one of {tuple(allowed)}, got {value!r}")


_FIELDS = {f.name for f in fields(FLaKEConfig)}

# Overrides that define each preset, applied on top of the FLaKEConfig defaults.
PRESETS: Dict[str, Dict[str, Any]] = {
    # Large corpora, best held-out coverage and distinctiveness on 20NG, no
    # transformer pass over the corpus.
    "default": {},
    # A phrase may represent a document without occurring in it.
    "semantic": dict(relevance="dense", idf_power=0.0),
    # Contextual chunk vectors; same encoder cost as KATM's membership mode.
    "transformer": dict(doc_encoder="transformer", relevance="occurrence",
                        chunking="tokenizer", idf_power=0.0),
    # Best class coverage on 20NG: contextual vectors + literal/semantic mix.
    "hybrid": dict(doc_encoder="transformer", relevance="hybrid",
                   chunking="tokenizer", idf_power=0.0),
    # Literary text: no pseudo-bigrams across stop words, archaic stop words.
    "prose": dict(contiguous_ngrams=True, extra_stop_words=ARCHAIC_STOPWORDS,
                  min_df=10, max_df=0.3),
    # K ~ 10-50: cover document groups so small themes get a first pick.
    "small_budget": dict(coverage_unit="theme"),
    # Rare topics matter more than distinctiveness (idf boosts rare noise).
    "rare_topics": dict(idf_power=0.0),
    # One document split into chunks; use FLaKE.fit_document.
    "document": dict(n_keyphrases=10, min_df=2, max_df=0.95, idf_power=1.0,
                     contiguous_ngrams=True, doc_fit_power=3.0, doc_fit_sample=64,
                     redundancy_threshold=0.7, substring_dedup=True),
    # Single words from one document (substring dedup would block "anxiety"
    # via "anti-anxiety"; idf over the chunks punishes the document's topic).
    "document_words": dict(n_keyphrases=10, min_df=2, max_df=0.95, idf_power=0.0,
                           ngram_range=(1, 1), contiguous_ngrams=True, doc_fit_power=3.0,
                           doc_fit_sample=64, redundancy_threshold=0.7, substring_dedup=False),
}


def available_presets() -> Dict[str, Dict[str, Any]]:
    """Preset name -> the overrides it applies (a copy)."""
    return {k: dict(v) for k, v in PRESETS.items()}


def make_config(preset: str = "default", **overrides) -> Tuple[FLaKEConfig, frozenset]:
    """Build a config from a preset plus explicit overrides. Returns the
    config and the set of option names that were set explicitly (by the preset
    or by overrides)."""
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; available: {sorted(PRESETS)}")
    unknown = set(overrides) - _FIELDS
    if unknown:
        raise TypeError(f"unknown FLaKE option(s): {sorted(unknown)}")
    merged = {**PRESETS[preset], **overrides}
    return FLaKEConfig(**merged), frozenset(merged)
