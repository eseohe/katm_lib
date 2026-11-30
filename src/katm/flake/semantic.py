"""Semantic ("dense") relevance for FLaKE, with size management.

Occurrence relevance scores a phrase only in chunks that contain it. Semantic
relevance compares every chunk with every phrase in embedding space, so a
passage can be represented by a phrase it never uses ("nhl" for a hockey post
that only says "goalie" and "overtime").

That is a nearest-neighbour search: for each chunk vector, find its most
similar phrase vectors. Backends:

  "exact"       blocked numpy matrix product - exact; cost n_chunks x n_vocab x dim
  "faiss-flat"  FAISS IndexFlatIP - exact, faster and lighter than numpy
  "faiss-hnsw"  FAISS HNSW graph - approximate, cost ~ n_chunks x log(n_vocab)
  "faiss-ivf"   FAISS inverted file (IVF) - approximate, good for very large vocabularies
  "auto"        exact below ``max_exact_flops``, otherwise faiss-hnsw (if installed)

Exactness: with candidate weights (idf) applied before the per-chunk top-M,
keeping M = n_per_doc per chunk and then the max over a passage's chunks gives
exactly the passage's top-n_per_doc (a phrase in a passage's top-N must be in
the top-N of the chunk where it peaks). FAISS cannot apply weights inside the
search, so it retrieves ``oversample`` x N neighbours, re-weights them and
keeps the top N - approximate.

Use ``estimate_semantic_cost`` before a run to see what it will cost.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import scipy.sparse as sp

BACKENDS = ("auto", "exact", "faiss-flat", "faiss-hnsw", "faiss-ivf")


def faiss_available() -> bool:
    try:
        import faiss  # noqa: F401
        return True
    except Exception:
        return False


def estimate_semantic_cost(n_chunks: int, n_vocab: int, dim: int = 384, backend: str = "exact",
                           gflops: float = 50.0) -> Dict:
    """Rough cost of semantic relevance. ``gflops``: sustained matrix-multiply
    throughput of the machine (about 30-80 on a laptop CPU, 1000+ on a GPU).
    Returns flops, estimated seconds and memory of the index."""
    exact_flops = 2.0 * n_chunks * n_vocab * dim
    if backend in ("exact", "faiss-flat"):
        flops = exact_flops
    elif backend == "faiss-hnsw":
        # ~ efSearch * log2(n) distance evaluations per query (M=32, efSearch~64)
        flops = 2.0 * n_chunks * dim * 64 * max(1.0, np.log2(max(n_vocab, 2))) * 4
    elif backend == "faiss-ivf":
        nlist = max(1, int(4 * np.sqrt(n_vocab)))
        nprobe = 16
        flops = 2.0 * n_chunks * dim * (nlist + nprobe * n_vocab / nlist)
    else:
        raise ValueError(f"unknown backend {backend!r}")
    idx_mb = n_vocab * dim * 4 / 1e6 * (1.0 if backend in ("exact", "faiss-flat", "faiss-ivf") else 1.4)
    return {"backend": backend, "flops": float(flops), "est_seconds": float(flops / (gflops * 1e9)),
            "exact_flops": exact_flops, "index_mb": idx_mb}


def choose_backend(n_chunks: int, n_vocab: int, dim: int = 384, max_exact_flops: float = 2e13) -> str:
    """"exact" while the exact product stays below ``max_exact_flops``
    (default 2e13, a few minutes on a laptop CPU), otherwise "faiss-hnsw"
    when FAISS is installed (else "exact", with a warning from the caller)."""
    if 2.0 * n_chunks * n_vocab * dim <= max_exact_flops or not faiss_available():
        return "exact"
    return "faiss-hnsw"


class SemanticIndex:
    """Nearest-phrase search over L2-normalised phrase embeddings (inner
    product = cosine). Picklable: FAISS indexes are serialised to bytes."""

    def __init__(self, phrase_emb: np.ndarray, backend: str = "exact", hnsw_m: int = 32,
                 ef_search: int = 128, ivf_nprobe: int = 16, seed: int = 0):
        if backend not in BACKENDS or backend == "auto":
            raise ValueError(f"backend must be one of {BACKENDS[1:]}")
        self.backend = backend
        self.E = np.ascontiguousarray(phrase_emb, dtype=np.float32)
        self.ef_search, self.ivf_nprobe = ef_search, ivf_nprobe
        self._index = None
        self._blob = None
        if backend != "exact":
            import faiss
            d = self.E.shape[1]
            if backend == "faiss-flat":
                idx = faiss.IndexFlatIP(d)
            elif backend == "faiss-hnsw":
                idx = faiss.IndexHNSWFlat(d, hnsw_m, faiss.METRIC_INNER_PRODUCT)
                idx.hnsw.efConstruction = 80
            else:
                nlist = max(1, int(4 * np.sqrt(len(self.E))))
                quant = faiss.IndexFlatIP(d)
                idx = faiss.IndexIVFFlat(quant, d, nlist, faiss.METRIC_INNER_PRODUCT)
                rng = np.random.RandomState(seed)
                train = self.E[rng.choice(len(self.E), min(len(self.E), 50 * nlist), replace=False)]
                idx.train(train)
            idx.add(self.E)
            self._index = idx

    # -- pickling (for worker processes)
    def __getstate__(self):
        st = self.__dict__.copy()
        if self._index is not None:
            import faiss
            st["_blob"] = faiss.serialize_index(self._index)
            st["_index"] = None
        return st

    def __setstate__(self, st):
        self.__dict__.update(st)
        if self._blob is not None and self._index is None:
            import faiss
            self._index = faiss.deserialize_index(self._blob)
            self._blob = None

    def _configure(self):
        if self.backend == "faiss-hnsw":
            self._index.hnsw.efSearch = self.ef_search
        elif self.backend == "faiss-ivf":
            self._index.nprobe = self.ivf_nprobe

    def search(self, Q: np.ndarray, m: int, weight: Optional[np.ndarray] = None,
               oversample: int = 4, block: int = 2048):
        """Top-m phrases per query row. Returns (indices, scores), both (n_q, m).
        ``weight`` (per phrase, >= 0) multiplies clipped similarities; exact for
        "exact", approximate (via oversampling) for FAISS backends."""
        n_q, n_v = len(Q), len(self.E)
        m = min(m, n_v)
        I = np.empty((n_q, m), dtype=np.int64)
        S = np.empty((n_q, m), dtype=np.float32)
        Q = np.ascontiguousarray(Q, dtype=np.float32)
        if self.backend == "exact":
            for a in range(0, n_q, block):
                sims = Q[a:a + block] @ self.E.T
                if weight is not None:
                    sims = np.maximum(sims, 0.0) * weight[None, :]
                top = np.argpartition(sims, -m, axis=1)[:, -m:]
                I[a:a + block] = top
                S[a:a + block] = np.take_along_axis(sims, top, axis=1)
            return I, np.maximum(S, 0.0)
        self._configure()
        mm = min(n_v, m * (oversample if weight is not None else 1))
        for a in range(0, n_q, block * 8):
            D, J = self._index.search(Q[a:a + block * 8], mm)
            J = np.where(J < 0, 0, J)
            D = np.maximum(D, 0.0)
            if weight is not None:
                D = D * weight[J]
            if mm > m:
                top = np.argpartition(D, -m, axis=1)[:, -m:]
                J = np.take_along_axis(J, top, axis=1)
                D = np.take_along_axis(D, top, axis=1)
            I[a:a + block * 8], S[a:a + block * 8] = J, D
        return I, S.astype(np.float32)


def semantic_relevance(chunk_vecs: np.ndarray, chunk_owner: np.ndarray, n_docs: int, index: SemanticIndex,
                       n_per_doc: int = 10, weight: Optional[np.ndarray] = None,
                       oversample: int = 4) -> sp.csr_matrix:
    """(docs x phrases) graph: for each document, its ``n_per_doc`` most
    similar phrases, similarity = max over the document's chunks."""
    I, S = index.search(chunk_vecs, n_per_doc, weight=weight, oversample=oversample)
    rows = np.repeat(chunk_owner, I.shape[1])
    R = _max_coo(rows, I.ravel(), S.ravel(), (n_docs, len(index.E)))
    from .core import _topn_per_row
    return _topn_per_row(R, n_per_doc)


def combine_max(*graphs: sp.spmatrix) -> sp.csr_matrix:
    """Element-wise max of several (docs x phrases) graphs (for relevance="hybrid")."""
    coos = [g.tocoo() for g in graphs]
    return _max_coo(np.concatenate([c.row for c in coos]), np.concatenate([c.col for c in coos]),
                    np.concatenate([c.data for c in coos]), coos[0].shape)


def _max_coo(rows, cols, vals, shape) -> sp.csr_matrix:
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    vals = np.asarray(vals, dtype=np.float32)
    keep = vals > 0
    rows, cols, vals = rows[keep], cols[keep], vals[keep]
    if not len(vals):
        return sp.csr_matrix(shape, dtype=np.float32)
    key = rows * shape[1] + cols
    order = np.argsort(key, kind="stable")
    key, vals = key[order], vals[order]
    uniq, starts = np.unique(key, return_index=True)
    best = np.maximum.reduceat(vals, starts)
    return sp.csr_matrix((best, (uniq // shape[1], uniq % shape[1])), shape=shape)


def plan_semantic_run(n_words: int, n_vocab: int, chunk_words: int = 150, dim: int = 384,
                      chunks_per_second: float = 40.0, gflops: float = 50.0,
                      budget_minutes: Optional[float] = None) -> Dict:
    """Back-of-the-envelope plan for a semantic run, before spending the time.

    ``chunks_per_second``: sentence-encoder throughput on your machine for
    ~150-word chunks (all-MiniLM-L6-v2: ~40/s on 2 CPU cores as measured
    here; typically several hundred on Apple MPS and thousands on a GPU -
    measure with a 1,000-chunk sample). ``gflops``: matrix-multiply speed.
    Returns estimated minutes for transformer encoding and for each search
    backend, index memory, a recommended backend, and - if ``budget_minutes``
    is given - how many parts to split the corpus into for
    extract_flake_keyphrases_partitioned (each part then has its own,
    smaller vocabulary, assumed to shrink like n_vocab ~ words^0.6).
    """
    n_chunks = int(n_words / chunk_words * 1.15)
    enc_min = n_chunks / chunks_per_second / 60
    out = {"n_chunks": n_chunks, "transformer_encode_min": enc_min, "backends": {}}
    for b in ("exact", "faiss-hnsw", "faiss-ivf"):
        e = estimate_semantic_cost(n_chunks, n_vocab, dim, b, gflops)
        out["backends"][b] = {"search_min": e["est_seconds"] / 60, "index_mb": e["index_mb"]}
    out["recommended_backend"] = choose_backend(n_chunks, n_vocab, dim)
    if budget_minutes:
        parts = 1
        while parts < 10_000:
            v = n_vocab * (1.0 / parts) ** 0.6
            per = (n_chunks / parts) / chunks_per_second / 60 + \
                estimate_semantic_cost(n_chunks // parts, int(v), dim, out["recommended_backend"], gflops)[
                    "est_seconds"] / 60
            if per <= budget_minutes:
                break
            parts *= 2
        out["suggested_parts"] = parts
        out["minutes_per_part"] = per
    return out
