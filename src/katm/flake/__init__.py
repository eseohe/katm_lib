"""FLaKE — Facility-Location Keyphrase Extraction.

Corpus-level keyphrase extraction that picks phrases which rank high inside
the documents they represent *and* together cover the corpus. A sparse
document x phrase relevance graph (each document's top-N phrases) is built
cheaply, and the phrase set maximising the facility-location objective
``F(S) = sum_d max_{c in S} R[d, c]`` is chosen by lazy greedy, which has the
(1 - 1/e) guarantee for this monotone submodular function.

See :class:`FLaKE` for the top-level estimator and :data:`PRESETS` for the
ready-made configurations. The lower-level pieces are organised by concern:

    katm.flake.model     — the FLaKE estimator
    katm.flake.config    — FLaKEConfig and PRESETS
    katm.flake.core      — chunk vectors, relevance graphs, the selector, in-memory extractor
    katm.flake.stream    — streaming and partitioned FLaKE for corpora larger than memory
    katm.flake.semantic  — exact / FAISS nearest-phrase search, cost estimation, run planning
    katm.flake.common    — embedder wrapper, stopwords, chunkers, candidate generation
"""

from .common import (
    ARCHAIC_STOPWORDS,
    ContiguousNgramAnalyzer,
    Embedder,
    StaticEmbedder,
    as_embedder,
    is_static_spec,
    build_candidates,
    chunk_text_by_words,
)
from .config import PRESETS, FLaKEConfig, available_presets
from .core import (
    composed_chunk_vectors,
    dense_relevance,
    extract_flake_document,
    extract_flake_keyphrases,
    name_like_phrases,
    occurrence_relevance,
    remove_common_directions,
    select_facility_location,
    select_pool_dedup,
    theme_relevance,
)
from .model import FLaKE
from .semantic import SemanticIndex, estimate_semantic_cost, plan_semantic_run
from .stream import (
    contextual_embed_streaming,
    extract_flake_keyphrases_partitioned,
    extract_flake_keyphrases_streaming,
    iter_parquet_texts,
    iter_text_files,
)

__all__ = [
    "FLaKE",
    "FLaKEConfig",
    "PRESETS",
    "available_presets",
    "Embedder",
    "StaticEmbedder",
    "as_embedder",
    "is_static_spec",
    "ARCHAIC_STOPWORDS",
    "ContiguousNgramAnalyzer",
    "build_candidates",
    "chunk_text_by_words",
    "extract_flake_keyphrases",
    "extract_flake_document",
    "extract_flake_keyphrases_streaming",
    "extract_flake_keyphrases_partitioned",
    "contextual_embed_streaming",
    "iter_text_files",
    "iter_parquet_texts",
    "select_facility_location",
    "select_pool_dedup",
    "composed_chunk_vectors",
    "remove_common_directions",
    "occurrence_relevance",
    "dense_relevance",
    "theme_relevance",
    "name_like_phrases",
    "SemanticIndex",
    "estimate_semantic_cost",
    "plan_semantic_run",
]

__version__ = "0.1.0"
