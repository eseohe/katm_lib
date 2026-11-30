"""Streaming FLaKE for corpora that do not fit in memory (SPGC, PG-19, ...).

Same method as ``katm.flake.extract_flake_keyphrases`` with its literary-prose
settings (composed chunk vectors, occurrence relevance, contiguous n-grams,
idf weighting, facility-location selection over passages), but the corpus is
read as a stream, several times, and never held in memory:

  pass 1a  unigram document frequencies                 (one Counter of words)
  pass 1b  n-gram (n >= 2) document frequencies, only for n-grams whose words
           all survived pass 1a - an n-gram cannot be more frequent than its
           rarest word, so this drops nothing that could pass ``min_df``
  ------   vocabulary = min_df <= df <= max_df; embed it once; SIF-clean
  pass 2   per shard of passages: chunk -> chunk-term matrix -> composed
           chunk vectors -> occurrence relevance -> keep each passage's top-N
           edges. Only the edges are kept (N per passage).
  select   lazy greedy facility location on the accumulated sparse graph

Memory is bounded by (a) the n-gram Counter of pass 1b, (b) one shard of
passages, (c) N edges per passage. If the pass-1 Counters exceed
``max_counter_items``, the rarest entries are pruned ("lossy counting"); the
largest pruned count is reported, and only phrases whose true df is within
that margin of ``min_df`` can be lost (never false positives). With no
pruning, results are identical to the in-memory version (see test).

Not supported in streaming mode (use core.extract_flake_keyphrases for these):
coverage_unit="theme", objective="concave", doc_encoder="distilled",
doc_fit_power, leave_one_out, substring_dedup and selection="pool_dedup".

Usage::

    from katm.flake.stream import (
        extract_flake_keyphrases_streaming, iter_text_files, iter_parquet_texts)

    corpus = lambda: iter_parquet_texts(["train-00000.parquet", ...])   # re-iterable
    phrases, info = extract_flake_keyphrases_streaming(
        corpus, n_keyphrases=5000, min_df=20, n_jobs=8, return_details=True)
"""
from __future__ import annotations

import gc
import glob
import heapq
import os
import re
import time
from collections import Counter
from typing import Callable, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import scipy.sparse as sp

from .common import (ARCHAIC_STOPWORDS, ContiguousNgramAnalyzer, as_embedder, chunk_text_by_words,
                     stopwords_for)
from .core import (_topn_per_row, composed_chunk_vectors, occurrence_relevance,
                    remove_common_directions, select_facility_location)
from .semantic import (SemanticIndex, choose_backend, combine_max, estimate_semantic_cost,
                       faiss_available, semantic_relevance)

Corpus = Union[Sequence[str], Callable[[], Iterable]]

# --------------------------------------------------------------------------- #
# Corpus readers (each returns a fresh iterator of (doc_id, text))
# --------------------------------------------------------------------------- #


def iter_text_files(pattern: str, encoding: str = "utf-8") -> Iterator[Tuple[str, str]]:
    """Yield (filename, text) for files matching a glob pattern, sorted."""
    for p in sorted(glob.glob(pattern)):
        with open(p, encoding=encoding, errors="replace") as f:
            yield os.path.basename(p), f.read()


def iter_parquet_texts(paths: Sequence[str], text_column: str = "text", id_column: Optional[str] = None,
                       batch_size: int = 32) -> Iterator[Tuple[str, str]]:
    """Yield (id, text) from parquet files (e.g. PG-19 on HuggingFace),
    streaming ``batch_size`` rows at a time."""
    import pyarrow.parquet as pq
    for p in paths:
        f = pq.ParquetFile(p)
        cols = [text_column] + ([id_column] if id_column else [])
        n = 0
        for batch in f.iter_batches(batch_size=batch_size, columns=cols):
            d = batch.to_pydict()
            for i, t in enumerate(d[text_column]):
                yield (d[id_column][i] if id_column else f"{os.path.basename(p)}:{n}"), t
                n += 1


def _as_factory(corpus: Corpus) -> Callable[[], Iterable]:
    if callable(corpus):
        return corpus
    if isinstance(corpus, (str, bytes)):
        raise TypeError("pass a list of texts or a zero-argument callable returning an iterator")
    return lambda: iter(corpus)


def _iter_passages(factory, segment_words: Optional[int]) -> Iterator[Tuple[int, str]]:
    """(source document index, passage text). Documents may be plain strings
    or (id, text) tuples."""
    for d, item in enumerate(factory()):
        text = item[1] if isinstance(item, tuple) else item
        if not text:
            continue
        if segment_words:
            for p in chunk_text_by_words(text, segment_words):
                yield d, p
        else:
            yield d, text


def _shards(it, size):
    buf = []
    for x in it:
        buf.append(x)
        if len(buf) >= size:
            yield buf
            buf = []
    if buf:
        yield buf


# --------------------------------------------------------------------------- #
# Worker state (module globals so forked / spawned workers can be initialised once)
# --------------------------------------------------------------------------- #
_W = {}


def _init_worker(state):
    _W.clear()
    _W.update(state)


_WORD = re.compile(r"[a-z][a-z'’\-]*")


def _pass1a(shard):
    """Unigram df of one shard, using the same tokens the analyzer keeps."""
    an = _W["analyzer_uni"]
    c = Counter()
    words = 0
    for _, text in shard:
        c.update(set(an(text)))
        words += text.count(" ") + 1
    return c, len(shard), words


def _pass1b(shard):
    an = _W["analyzer_ngram"]
    c = Counter()
    for _, text in shard:
        c.update(set(an(text)))
    return c


def _pass2(job):
    shard, first_passage = job
    from sklearn.feature_extraction.text import CountVectorizer
    cv = _W.get("cv")
    if cv is None:
        cv = CountVectorizer(analyzer=_W["analyzer_full"], vocabulary=_W["vocab"])
        cv.fit([""])
        _W["cv"] = cv
    chunks, owner = [], []
    for j, (_, text) in enumerate(shard):
        cs = chunk_text_by_words(text, _W["chunk_words"])
        chunks.extend(cs)
        owner.extend([j] * len(cs))
    owner = np.asarray(owner, dtype=np.int64)
    CT = cv.transform(chunks).tocsr()
    if _W.get("embedder") is not None:      # doc_encoder="transformer" (runs in the main process)
        V = np.asarray(_W["embedder"].encode(chunks, batch_size=_W["chunk_batch_size"]), dtype=np.float32)
    else:
        V = composed_chunk_vectors(CT, _W["score_emb"], _W["doc_freq"], _W["n_passages"])
    rel, w = _W["relevance"], _W["cand_weight"]
    graphs = []
    if rel in ("occurrence", "hybrid"):
        R = occurrence_relevance(CT, V, _W["score_emb"], owner, len(shard))
        if w is not None:
            R = (R @ sp.diags(w)).tocsr()
        graphs.append(R)
    if rel in ("dense", "hybrid"):
        if _W.get("faiss_threads") and _W["index"].backend != "exact":
            import faiss
            faiss.omp_set_num_threads(_W["faiss_threads"])
        Rs = semantic_relevance(V, owner, len(shard), _W["index"], _W["n_per_doc"], weight=w,
                                oversample=_W["oversample"])
        if rel == "hybrid":
            Rs = Rs * _W["semantic_weight"]
        graphs.append(Rs)
    R = graphs[0] if len(graphs) == 1 else combine_max(*graphs)
    R = _topn_per_row(R, _W["n_per_doc"]).tocoo()
    return (R.row.astype(np.int64) + first_passage, R.col.astype(np.int32), R.data.astype(np.float32),
            len(chunks))


def _run(fn, jobs, n_jobs, state, mp_context=None):
    """Map fn over a (lazy) job iterator, at most 2*n_jobs jobs in flight, in order."""
    if n_jobs <= 1:
        _init_worker(state)
        for j in jobs:
            yield fn(j)
        return
    import multiprocessing as mp
    ctx = mp.get_context(mp_context)  # None = platform default (fork on Linux, spawn on macOS)
    with ctx.Pool(n_jobs, initializer=_init_worker, initargs=(state,)) as pool:
        pending = []
        for j in jobs:
            pending.append(pool.apply_async(fn, (j,)))
            if len(pending) >= 2 * n_jobs:
                yield pending.pop(0).get()
        for r in pending:
            yield r.get()


def _prune(counter: Counter, max_items: int, floor: int) -> int:
    """Drop the rarest entries until the Counter is at most max_items/2.
    Returns the largest dropped count (0 if nothing dropped)."""
    if len(counter) <= max_items:
        return floor
    counts = np.fromiter(counter.values(), dtype=np.int64, count=len(counter))
    thr = int(np.partition(counts, len(counts) - max_items // 2)[len(counts) - max_items // 2])
    for k in [k for k, v in counter.items() if v < thr]:
        del counter[k]
    return max(floor, thr - 1)


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def extract_flake_keyphrases_streaming(
    corpus: Corpus,
    embedder=None,
    n_keyphrases: int = 1000,
    ngram_range: Tuple[int, int] = (1, 2),
    language: str = "english",
    min_df: int = 10,
    max_df: float = 0.3,
    segment_words: Optional[int] = 500,
    chunk_words: int = 150,
    n_per_doc: int = 10,
    idf_power: float = 1.0,
    remove_common_components: int = 1,
    extra_stop_words: Optional[Iterable[str]] = ARCHAIC_STOPWORDS,
    exclude_phrases: Optional[Iterable[str]] = None,
    redundancy_threshold: Optional[float] = None,
    relevance: str = "occurrence",
    dense_backend: str = "auto",
    max_exact_flops: float = 2e13,
    oversample: int = 4,
    ef_search: int = 128,
    semantic_weight: float = 0.7,
    doc_encoder: str = "composed",
    chunk_batch_size: int = 64,
    shard_size: int = 2000,
    n_jobs: int = 1,
    mp_context: Optional[str] = None,
    max_counter_items: int = 30_000_000,
    batch_size: int = 256,
    verbose: bool = True,
    return_details: bool = False,
):
    """Streaming FLaKE. ``corpus`` is a list of texts or a zero-argument
    callable returning a *fresh* iterator of texts or (id, text) pairs - it is
    read three times. Documents are split into ``segment_words``-word passages
    (None = use documents as-is); passages are the coverage unit.

    ``min_df`` / ``max_df`` are counted in passages. ``n_jobs`` > 1 runs the
    corpus passes in worker processes (memory per worker ~ one shard).
    ``relevance``: "occurrence" (default; phrase must occur in the chunk),
    "dense" (semantic: nearest phrases in embedding space, occurrence not
    required) or "hybrid": max(occurrence score, ``semantic_weight`` x dense
    score) per (passage, phrase), then top-N - literal matches keep their
    full score, semantic-only matches compete at a discount (default 0.7).
    ``dense_backend``: "auto" | "exact" | "faiss-flat" | "faiss-hnsw" |
    "faiss-ivf" (see semantic.py). "auto" uses exact search while the
    estimated product n_chunks x n_vocab x dim stays below ``max_exact_flops``,
    else FAISS HNSW. The estimate is logged before pass 2.

    ``doc_encoder``: "composed" (default; no transformer pass over the
    corpus) or "transformer" (each chunk is encoded by the sentence encoder -
    contextual vectors, needed for good semantic matching on prose; pass 2
    then runs in the main process so the model is loaded once - use a GPU /
    Apple MPS ``device`` on the embedder). Phrase scores use the raw phrase
    embeddings in that case (no common-component removal).

    ``mp_context``: multiprocessing start method ("spawn", "fork", ...;
    None = platform default).
    ``extra_stop_words`` defaults to ARCHAIC_STOPWORDS (set None to disable).

    Returns phrases in greedy pick order, or (phrases, info) with timings,
    vocabulary, document frequencies, gains, the passage graph, the passage ->
    source-document map and pruning statistics.
    """
    factory = _as_factory(corpus)
    log = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)
    t, T0 = {}, time.perf_counter()

    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    stop = set(ENGLISH_STOP_WORDS) if language == "english" else set(stopwords_for(language))
    stop |= set(extra_stop_words or ())
    lo, hi = ngram_range

    # ---------------- pass 1a: unigram df
    t0 = time.perf_counter()
    uni = Counter()
    n_passages, src_doc = 0, []
    floor_uni = 0
    state = {"analyzer_uni": ContiguousNgramAnalyzer(stop, (1, 1))}

    def jobs_with_src():
        for shard in _shards(_iter_passages(factory, segment_words), shard_size):
            src_doc.append(np.fromiter((d for d, _ in shard), dtype=np.int64, count=len(shard)))
            yield shard

    n_words = 0
    for c, n, nw in _run(_pass1a, jobs_with_src(), n_jobs, state, mp_context):
        uni.update(c)
        n_passages += n
        n_words += nw
        floor_uni = _prune(uni, max_counter_items, floor_uni)
    src_doc = np.concatenate(src_doc) if src_doc else np.zeros(0, np.int64)
    if n_passages == 0:
        return ([], {}) if return_details else []
    max_count = max_df * n_passages if isinstance(max_df, float) else max_df
    min_df_eff = min(max(1, min_df), n_passages)
    keep_words = {w for w, v in uni.items() if v >= min_df_eff}
    t["pass1a_unigrams"] = time.perf_counter() - t0
    log(f"[pass 1a] {n_passages:,} passages from {int(src_doc.max()) + 1:,} documents; "
        f"{len(uni):,} word types, {len(keep_words):,} with df >= {min_df_eff} ({t['pass1a_unigrams']:.0f}s)")

    # ---------------- pass 1b: n-gram df restricted to frequent words
    t0 = time.perf_counter()
    df_counter = Counter({w: v for w, v in uni.items() if lo <= 1 <= hi and w in keep_words})
    del uni
    floor_ng = 0
    if hi >= 2:
        an_ng = ContiguousNgramAnalyzer(stop, (max(lo, 2), hi), allowed=keep_words)
        ng = Counter()
        state = {"analyzer_ngram": an_ng}
        for c in _run(_pass1b, _shards(_iter_passages(factory, segment_words), shard_size), n_jobs, state,
                          mp_context):
            ng.update(c)
            floor_ng = _prune(ng, max_counter_items, floor_ng)
        df_counter.update({k: v for k, v in ng.items() if v >= min_df_eff})
        del ng
        gc.collect()
    t["pass1b_ngrams"] = time.perf_counter() - t0

    vocab = sorted(k for k, v in df_counter.items() if min_df_eff <= v <= max_count)
    if exclude_phrases:
        drop = set(exclude_phrases)
        vocab = [v for v in vocab if v not in drop]
    doc_freq = np.array([df_counter[v] for v in vocab], dtype=np.float64)
    del df_counter
    log(f"[pass 1b] vocabulary: {len(vocab):,} phrases (min_df={min_df_eff}, max_df={max_df}); "
        f"prune floor uni={floor_uni} ngram={floor_ng} ({t['pass1b_ngrams']:.0f}s)")
    if not vocab:
        return ([], {}) if return_details else []

    # ---------------- embed vocabulary once
    t0 = time.perf_counter()
    emb = as_embedder(embedder)
    cand_emb = np.asarray(emb.encode(vocab, batch_size=batch_size), dtype=np.float32)
    if doc_encoder not in ("composed", "transformer"):
        raise ValueError("doc_encoder must be 'composed' or 'transformer'")
    score_emb = remove_common_directions(cand_emb, remove_common_components) \
        if (remove_common_components and doc_encoder == "composed") else cand_emb
    cand_weight = None
    if idf_power:
        idf = np.log((1.0 + n_passages) / (1.0 + doc_freq)) + 1.0
        cand_weight = ((idf / idf.max()) ** idf_power).astype(np.float32)
    t["embed_vocabulary"] = time.perf_counter() - t0
    log(f"[embed] {len(vocab):,} phrases ({t['embed_vocabulary']:.0f}s)")

    # ---------------- semantic index (relevance="dense"/"hybrid")
    if relevance not in ("occurrence", "dense", "hybrid"):
        raise ValueError("relevance must be 'occurrence', 'dense' or 'hybrid'")
    index, backend = None, None
    est_chunks = int(n_words / max(chunk_words, 1) * 1.15) + n_passages
    if relevance != "occurrence":
        t0 = time.perf_counter()
        backend = dense_backend
        if backend == "auto":
            backend = choose_backend(est_chunks, len(vocab), score_emb.shape[1], max_exact_flops)
        if backend != "exact" and not faiss_available():
            raise ImportError("FAISS backend requested but faiss is not installed (pip install faiss-cpu)")
        ex = estimate_semantic_cost(est_chunks, len(vocab), score_emb.shape[1], "exact")
        ch = estimate_semantic_cost(est_chunks, len(vocab), score_emb.shape[1], backend)
        log(f"[semantic] ~{est_chunks:,} chunks x {len(vocab):,} phrases: exact = {ex['exact_flops']:.1e} flops "
            f"(~{ex['est_seconds'] / 60:.0f} min at 50 GFLOP/s); using {backend} (~{ch['est_seconds'] / 60:.1f} min)")
        if backend == "exact" and ex["exact_flops"] > max_exact_flops:
            log("[semantic] WARNING: exact search above max_exact_flops and FAISS not installed - this will be slow")
        index = SemanticIndex(score_emb, backend, ef_search=ef_search)
        t["build_index"] = time.perf_counter() - t0

    if doc_encoder == "transformer":
        log(f"[plan] transformer encoding of ~{est_chunks:,} chunks: ~{est_chunks / 40 / 60:.0f} min at 40 chunks/s "
            f"(2 CPU cores), ~{est_chunks / 500 / 60:.0f} min at 500/s (Apple MPS / GPU)")

    # ---------------- pass 2: passage graph
    t0 = time.perf_counter()
    state = {"analyzer_full": ContiguousNgramAnalyzer(stop, ngram_range), "vocab": vocab,
             "score_emb": score_emb, "doc_freq": doc_freq, "n_passages": n_passages,
             "cand_weight": cand_weight, "n_per_doc": n_per_doc, "chunk_words": chunk_words,
             "relevance": relevance, "index": index, "oversample": oversample,
             "semantic_weight": semantic_weight,
             "embedder": emb if doc_encoder == "transformer" else None, "chunk_batch_size": chunk_batch_size,
             "faiss_threads": 1 if n_jobs > 1 else None}

    def jobs2():
        first = 0
        for shard in _shards(_iter_passages(factory, segment_words), shard_size):
            yield shard, first
            first += len(shard)

    rows, cols, vals, n_chunks = [], [], [], 0
    if doc_encoder == "transformer" and n_jobs > 1:
        log("[pass 2] doc_encoder='transformer': running pass 2 in the main process (model loaded once)")
    n_jobs2 = 1 if doc_encoder == "transformer" else n_jobs
    for r, c, v, nc in _run(_pass2, jobs2(), n_jobs2, state, mp_context):
        rows.append(r); cols.append(c); vals.append(v); n_chunks += nc
    R = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(n_passages, len(vocab)))
    del rows, cols, vals
    t["pass2_graph"] = time.perf_counter() - t0
    log(f"[pass 2] {n_chunks:,} chunks, graph {R.nnz:,} edges ({t['pass2_graph']:.0f}s)")

    # ---------------- selection
    t0 = time.perf_counter()
    idx, gains = select_facility_location(R, n_keyphrases, "facility", 0.0, cand_emb, redundancy_threshold)
    t["selection"] = time.perf_counter() - t0
    t["total"] = time.perf_counter() - T0
    log(f"[select] {len(idx):,} phrases ({t['selection']:.1f}s); total {t['total']:.0f}s")
    phrases = [vocab[i] for i in idx]
    if not return_details:
        return phrases
    served = np.asarray(R[:, idx].max(axis=1).todense()).ravel() > 0 if idx else np.zeros(n_passages, bool)
    return phrases, {
        "indices": idx, "gains": gains, "candidates": vocab, "doc_freq": doc_freq,
        "candidate_embeddings": cand_emb, "relevance": R, "passage_source": src_doc,
        "n_passages": n_passages, "n_chunks": n_chunks, "timings": t,
        "passage_coverage": float(served.mean()),
        "prune_floor": {"unigram": floor_uni, "ngram": floor_ng},
        "relevance_mode": relevance, "dense_backend": backend, "n_words": n_words, "doc_encoder": doc_encoder,
    }


# --------------------------------------------------------------------------- #
# Streaming contextual embedding (reservoir-sampled occurrences)
# --------------------------------------------------------------------------- #
def contextual_embed_streaming(
    phrases: Sequence[str], corpus: Corpus, embedder=None, max_occurrences: int = 20,
    seed: int = 0, batch_size: int = 64,
) -> Tuple[np.ndarray, dict]:
    """Streaming counterpart of KATM's ``_contextual_embed_keyphrases``
    (topic_model.py): embed each anchor phrase from its actual occurrences
    in the corpus (the containing sentence, averaged over several), instead
    of the bare phrase string in isolation - see that function's own
    docstring for why bare-phrase embedding is the problem this fixes (a
    short polysemous phrase collapses to its default dictionary sense,
    regardless of how it's actually used in the fitted corpus - confirmed
    directly on 20 Newsgroups and ELTeC to be the single biggest quality
    lever found this project, bigger than any clustering-side or anchor-
    selection-side change tried).

    Why this needs a DIFFERENT mechanism at streaming scale (not just the
    in-memory version run on more data): the in-memory version loops "for
    each phrase, scan every document, stop at the first max_occurrences
    found" - fine for a few thousand in-memory documents, but two things
    break at SPGC/PG-19 scale:

    1. It requires the whole document list in memory - exactly what
       flake_stream.py's other passes were built to avoid.
    2. "First max_occurrences found" silently biases toward whichever
       shard/file happens to be read first. A common word is already fully
       sampled from book 1 of a 28,000-book stream and never draws context
       from book 20,000 at all - which defeats the actual point of
       contextual embedding (capturing how the CORPUS AS A WHOLE uses a
       phrase), not a minor approximation.

    Mechanism: ONE streaming pass over the corpus (reusing the same
    (id, text) iteration every other pass in this module uses - no change
    needed to those passes, this is a new, independent pass, typically run
    AFTER anchor selection on just the selected anchors, which is a much
    smaller set than the full candidate vocabulary). Per sentence, find
    every anchor occurrence with a WORD-INDEXED scan (a dict from each
    phrase's first word to its remaining words + index) rather than a
    combined regex alternation of all phrases - inverted from the in-memory
    version's "for each phrase, scan every document" into "for each
    document, check all phrases at once", which is the only way to do this
    in a single streaming pass without re-reading the corpus once per
    anchor. The word-index matters, not just the inversion: a first attempt
    used one combined "(p1|p2|...|p1000)" regex instead, which is O(n_phrases)
    work per text position in Python's re engine (no shared-prefix
    optimization across alternatives) - confirmed directly on a 2,488-book
    sample, where it was still running after 30+ minutes. The word-indexed
    version is a hash lookup per word, O(corpus length) regardless of how
    many phrases are being searched for. For each occurrence, reservoir
    sampling (Algorithm R) decides whether it enters that phrase's sample,
    so the final up-to-``max_occurrences`` sentences per phrase are a
    UNIFORM RANDOM sample of every occurrence seen so far in the corpus,
    not the first-found ones - memory bounded by len(phrases) x
    max_occurrences sentences, regardless of corpus size.

    Args:
        phrases: anchor phrases to embed (typically the already-selected
            anchor set, not the full candidate vocabulary - the combined
            regex and reservoir bookkeeping scale with len(phrases), so
            running this on tens of thousands of raw candidates instead of
            a selected anchor pool of hundreds-to-low-thousands would be
            needlessly expensive).
        corpus: same Corpus type every other function in this module takes
            (a callable returning a fresh (id, text) iterator, or iter_text_files
            / iter_parquet_texts). Iterated once.
        embedder: as_embedder(embedder) is used if not already an embedder.
        max_occurrences: reservoir size per phrase. Unlike the in-memory
            version's effective cap, there's no reason to keep this small
            just because the corpus is huge - a bigger corpus means MORE
            good context is available, so raising this (e.g. 50-100) is
            reasonable and only costs a slightly bigger final embedding
            batch, not a slower streaming pass (the pass itself is one
            linear read regardless of max_occurrences).
        seed: reservoir-sampling RNG seed, for reproducibility.
        batch_size: passed to the final embedder.encode() call.

    Returns:
        (embeddings, info) - (len(phrases), D) ndarray (phrases with zero
        occurrences anywhere fall back to their bare-phrase embedding, same
        policy as the in-memory version), and info = {"occurrences_seen":
        per-phrase total occurrence count (not just the kept sample - lets
        you tell a phrase sampled from 3 of its 4 total occurrences apart
        from one sampled from 3 of its 40,000), "n_docs": documents streamed,
        "timings": {...}}.
    """
    import random
    from nltk.tokenize import sent_tokenize

    t = {}
    t0 = time.perf_counter()
    emb = as_embedder(embedder)
    n = len(phrases)
    rng = random.Random(seed)

    # Word-indexed matcher, NOT a combined regex alternation: Python's re
    # engine has no shared-prefix optimization across alternatives, so
    # matching a single "(p1|p2|...|p1000)" pattern against every sentence
    # costs O(n_phrases) work per text position (confirmed directly - it
    # took >30 minutes and was still running on a 2,488-book sample, for
    # what should be a one-pass linear scan). Indexing candidates by their
    # FIRST WORD and only comparing the (typically 0-2) remaining words at
    # matching positions makes this O(corpus length) regardless of how many
    # phrases are being searched for - a hash lookup per word, not a few
    # hundred to a thousand regex alternatives retried at every position.
    _word_re = re.compile(r"[a-zA-Z][a-zA-Z\-]*")
    first_word_index: dict = {}
    for i, p in enumerate(phrases):
        parts = p.lower().split()
        if not parts:
            continue
        first_word_index.setdefault(parts[0], []).append((tuple(parts[1:]), i))

    reservoirs: List[List[str]] = [[] for _ in range(n)]
    seen = np.zeros(n, dtype=np.int64)

    factory = _as_factory(corpus)
    n_docs = 0
    for _, text in factory():
        n_docs += 1
        for sent in sent_tokenize(text):
            words = _word_re.findall(sent)
            if not words:
                continue
            lower = [w.lower() for w in words]
            n_words = len(lower)
            for wi in range(n_words):
                cands = first_word_index.get(lower[wi])
                if not cands:
                    continue
                for rest, pi in cands:
                    L = len(rest)
                    if L == 0 or (wi + L < n_words and tuple(lower[wi + 1:wi + 1 + L]) == rest):
                        seen[pi] += 1
                        if len(reservoirs[pi]) < max_occurrences:
                            reservoirs[pi].append(sent)
                        else:
                            j = rng.randint(0, int(seen[pi]) - 1)
                            if j < max_occurrences:
                                reservoirs[pi][j] = sent
    t["scan"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    flat_snippets: List[str] = []
    snippet_owner: List[int] = []
    for pi, snippets in enumerate(reservoirs):
        for s in snippets:
            flat_snippets.append(s)
            snippet_owner.append(pi)
    fallback_indices = [pi for pi in range(n) if seen[pi] == 0]

    snippet_embs = emb.encode(flat_snippets, batch_size=batch_size) if flat_snippets else None
    fallback_embs = (
        emb.encode([phrases[pi] for pi in fallback_indices], batch_size=batch_size)
        if fallback_indices else None
    )
    dim = (snippet_embs.shape[1] if snippet_embs is not None
          else fallback_embs.shape[1] if fallback_embs is not None else 0)
    out = np.zeros((n, dim), dtype=np.float32)
    if snippet_embs is not None:
        sums = np.zeros((n, dim), dtype=np.float32)
        counts = np.zeros(n, dtype=np.int64)
        for row_emb, pi in zip(snippet_embs, snippet_owner):
            sums[pi] += row_emb
            counts[pi] += 1
        nz = counts > 0
        out[nz] = sums[nz] / counts[nz, None]
    if fallback_embs is not None:
        for row_emb, pi in zip(fallback_embs, fallback_indices):
            out[pi] = row_emb
    t["embed"] = time.perf_counter() - t0

    return out, {"occurrences_seen": seen, "n_docs": n_docs, "timings": t}


# --------------------------------------------------------------------------- #
# Partitioned runs: process a huge corpus part by part, select once
# --------------------------------------------------------------------------- #
def extract_flake_keyphrases_partitioned(
    parts: Sequence[Corpus],
    embedder=None,
    n_keyphrases: int = 1000,
    save_dir: Optional[str] = None,
    part_names: Optional[Sequence[str]] = None,
    redundancy_threshold: Optional[float] = None,
    verbose: bool = True,
    return_details: bool = False,
    **stream_kwargs,
):
    """Run the streaming extractor on each part separately (each with its own
    vocabulary, document frequencies and, for relevance="dense", its own
    nearest-neighbour index), keep only each part's passage graph, then merge
    the graphs on phrase strings and run ONE facility-location selection over
    all passages of all parts.

    Use it when a single run is too large for the machine (vocabulary, index
    or time), or to spread work over sessions: with ``save_dir`` every part's
    graph is saved as ``<save_dir>/<name>.npz`` and re-used if it already
    exists, so an interrupted run resumes at the next unfinished part.

    Differences from one big run: min_df / max_df / idf are per part (a phrase
    must be frequent within at least one part), and relevance scores use each
    part's own idf. The selection itself is global.

    ``stream_kwargs`` go to ``extract_flake_keyphrases_streaming`` (min_df,
    relevance, dense_backend, n_jobs, ...).
    """
    log = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)
    emb = as_embedder(embedder)
    names = list(part_names) if part_names else [f"part{i:03d}" for i in range(len(parts))]
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    vocab_index: dict = {}
    emb_rows: List[np.ndarray] = []
    rows, cols, vals, part_of_passage, src_doc = [], [], [], [], []
    offset, timings = 0, {}
    for p_i, (name, part) in enumerate(zip(names, parts)):
        path = os.path.join(save_dir, f"{name}.npz") if save_dir else None
        t0 = time.perf_counter()
        if path and os.path.exists(path):
            z = np.load(path, allow_pickle=False)
            cand = list(z["candidates"]); R = sp.csr_matrix((z["data"], z["indices"], z["indptr"]),
                                                            shape=tuple(z["shape"]))
            cemb, src = z["cand_emb"], z["passage_source"]
            log(f"[{name}] loaded {path} ({R.shape[0]:,} passages, {len(cand):,} phrases)")
        else:
            log(f"[{name}] running ...")
            _, info = extract_flake_keyphrases_streaming(part, emb, 0, return_details=True, verbose=verbose,
                                                         **stream_kwargs)
            if not info:
                continue
            cand, R = info["candidates"], info["relevance"].tocsr()
            cemb, src = info["candidate_embeddings"], info["passage_source"]
            if path:
                np.savez(path, candidates=np.array(cand), data=R.data, indices=R.indices, indptr=R.indptr,
                         shape=np.array(R.shape), cand_emb=cemb, passage_source=src)
        timings[name] = time.perf_counter() - t0
        # map this part's columns into the global vocabulary
        remap = np.empty(len(cand), dtype=np.int64)
        for j, c in enumerate(cand):
            g = vocab_index.get(c)
            if g is None:
                g = vocab_index[c] = len(vocab_index)
                emb_rows.append(cemb[j])
            remap[j] = g
        coo = R.tocoo()
        rows.append(coo.row.astype(np.int64) + offset)
        cols.append(remap[coo.col])
        vals.append(coo.data.astype(np.float32))
        part_of_passage.append(np.full(R.shape[0], p_i, dtype=np.int32))
        src_doc.append(src)
        offset += R.shape[0]
    vocab = [None] * len(vocab_index)
    for c, g in vocab_index.items():
        vocab[g] = c
    G = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(offset, len(vocab)))
    E = np.stack(emb_rows).astype(np.float32)
    t0 = time.perf_counter()
    idx, gains = select_facility_location(G, n_keyphrases, "facility", 0.0, E, redundancy_threshold)
    timings["selection"] = time.perf_counter() - t0
    phrases = [vocab[i] for i in idx]
    log(f"[merge] {len(names)} parts, {offset:,} passages, {len(vocab):,} phrases, {G.nnz:,} edges; "
        f"selected {len(phrases):,} ({timings['selection']:.1f}s)")
    if not return_details:
        return phrases
    return phrases, {"indices": idx, "gains": gains, "candidates": vocab, "relevance": G,
                     "candidate_embeddings": E, "passage_part": np.concatenate(part_of_passage),
                     "passage_source": src_doc, "timings": timings}
