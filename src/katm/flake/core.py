"""FLaKE - Facility-Location Keyphrase Extraction for large corpora.

Goal: pick a corpus-level keyphrase set that is (a) locally *salient* - each
phrase ranks high inside the documents it represents - and (b) *covering* -
together the phrases represent as many documents as possible, instead of
piling onto the dominant theme.

Idea
----
Build a sparse bipartite **relevance graph** R (documents x candidates),
where R[d, c] is a KeyBERT-style score of phrase c inside document d, kept
only for each document's top-N phrases. Then choose the phrase set S that
maximises the **facility-location** objective

        F(S) = sum_d  max_{c in S} R[d, c]

i.e. every document is "served" by its best selected phrase. F is monotone
submodular, so lazy greedy gives the (1 - 1/e) approximation guarantee and
runs in near-linear time on the sparse graph.

How this relates to the older KATM ``ranking_mode="membership"`` (global mode): membership ranks
phrases by sum_d 1[c in topN(d)] - a *modular* score in which every phrase is
scored independently. That is exactly the first greedy step of max-coverage
with no diminishing returns, so membership keeps rewarding near-duplicates
that win the *same* documents ("bipolar", "bipolar disorder", "bipolar meds").
FLaKE adds the diminishing returns: once a document is served, another phrase
gains only by serving it *better*, so budget flows to still-unserved
documents - which is where coverage comes from.

Speed for large corpora
-----------------------
The expensive part of both membership mode and GSC is the transformer pass
over the whole corpus plus a dense (candidates x chunks) similarity matrix.
FLaKE removes both bottlenecks:

* ``relevance="occurrence"`` (default) scores a phrase only in chunks where
  it actually occurs (exactly what per-document KeyBERT does). Cost is
  O(nnz(chunk-term matrix) x dim) instead of O(n_candidates x n_chunks x dim).
* ``doc_encoder="composed"`` never runs the transformer on the corpus: a chunk
  vector is the TF-IDF-weighted sum of the embeddings of the candidate
  phrases it contains. The only transformer pass is over the candidate
  vocabulary (tens of thousands of short strings), so encoder cost no longer
  grows with corpus length. ``doc_encoder="transformer"`` encodes chunks with
  the sentence-transformer as usual.
* ``relevance="dense"`` reproduces membership's any-candidate-vs-any-chunk
  relevance (blocked, memory-safe) for an apples-to-apples comparison of the
  selection step alone.

Knobs
-----
* ``objective``: ``"facility"`` (one best phrase per document) or
  ``"concave"`` (sqrt of summed relevance - lets a document contribute to
  several phrases, with diminishing returns).
* ``relevance_weight`` (lambda >= 0): adds lambda * sum_d R[d, c] - a modular
  "rank high" term. 0 = pure coverage; large values approach a
  relevance-sum ranking. The objective stays monotone submodular.
* ``redundancy_threshold``: optional hard cap on cosine similarity between
  any two selected phrases (removes surface variants that live in different
  documents and therefore slip past the coverage term).
"""
from __future__ import annotations

import heapq
import re
from collections import Counter
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp

from .common import (as_embedder, build_candidates, chunk_corpus, chunk_text_by_words,
                     chunk_text_for_embedding)


# --------------------------------------------------------------------------- #
# Chunk vectors
# --------------------------------------------------------------------------- #
def composed_chunk_vectors(chunk_term: sp.csr_matrix, cand_emb: np.ndarray,
                           doc_freq: np.ndarray, n_docs: int, return_parts: bool = False):
    """Transformer-free chunk embeddings: sublinear-TF x IDF weighted sum of
    the candidate-phrase embeddings occurring in the chunk, L2-normalised.
    return_parts=True also returns the weight matrix X (chunk x candidate) and
    the norms of the unnormalised sums - what leave-one-out relevance needs."""
    X = chunk_term.tocsr().astype(np.float32, copy=True)
    X.data = 1.0 + np.log(X.data)
    idf = (np.log((1.0 + n_docs) / (1.0 + doc_freq)) + 1.0).astype(np.float32)
    X = (X @ sp.diags(idf)).tocsr()
    V = np.asarray(X @ cand_emb, dtype=np.float32)
    norms = np.linalg.norm(V, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    if return_parts:
        return V / norms, X, norms.ravel()
    return V / norms


def remove_common_directions(E: np.ndarray, n_components: int = 1) -> np.ndarray:
    """Centre the candidate embeddings and project out their top principal
    direction(s), then re-normalise (the SIF "common component removal"
    trick, Arora et al. 2017). Without it, generic high-frequency words
    ("use", "time", "people") sit near the centroid of every composed chunk
    vector and win every document's top-N. Used only by doc_encoder="composed"
    (chunk vectors and candidates must live in the same space)."""
    X = E - E.mean(axis=0, keepdims=True)
    if n_components > 0:
        _, _, Vt = np.linalg.svd(X[: min(len(X), 20000)], full_matrices=False)
        U = Vt[:n_components]
        X = X - (X @ U.T) @ U
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return (X / n).astype(np.float32)


def distilled_chunk_vectors(chunks, chunk_term, cand_emb, doc_freq, n_docs, emb,
                            sample_frac=0.1, min_sample=500, ridge_alpha=1.0, seed=0,
                            batch_size=32, holdout=0.1):
    """Middle option between "composed" and "transformer".

    1. Transformer-encode a random sample of chunks (``sample_frac``, at least
       ``min_sample``).
    2. Fit a ridge regression from each chunk's composed vector (TF-IDF-
       weighted sum of raw phrase embeddings) to its transformer embedding on
       that sample - a linear "distillation" of the encoder.
    3. Predict transformer-space vectors for every other chunk; sampled chunks
       keep their real embedding.

    Transformer cost is ``sample_frac`` of the full pass. Returns (vectors,
    info) where info reports the mean cosine between predicted and real
    embeddings on a held-out slice of the sample (fidelity of the map).
    """
    n = len(chunks)
    F = composed_chunk_vectors(chunk_term, cand_emb, doc_freq, n_docs)  # (n, d), raw space
    m = min(n, max(int(round(sample_frac * n)), min_sample))
    rng = np.random.RandomState(seed)
    s = np.sort(rng.choice(n, m, replace=False))
    T = np.asarray(emb.encode([chunks[i] for i in s], batch_size=batch_size), dtype=np.float32)
    if m == n:
        return T / np.linalg.norm(T, axis=1, keepdims=True), {"n_sampled": m, "fidelity": 1.0}

    def fit(Fs, Ts):
        mu_f, mu_t = Fs.mean(0), Ts.mean(0)
        A = Fs - mu_f
        W = np.linalg.solve(A.T @ A + ridge_alpha * np.eye(A.shape[1]), A.T @ (Ts - mu_t))
        return lambda X: (X - mu_f) @ W + mu_t

    # fidelity check on a held-out slice of the sample
    h = max(1, int(holdout * m))
    perm = rng.permutation(m)
    pred = fit(F[s[perm[h:]]], T[perm[h:]])(F[s[perm[:h]]])
    pred /= np.maximum(np.linalg.norm(pred, axis=1, keepdims=True), 1e-9)
    fidelity = float(np.mean(np.sum(pred * T[perm[:h]], axis=1)))
    composed_fid = float(np.mean(np.sum(F[s[perm[:h]]] * T[perm[:h]], axis=1)))

    V = fit(F[s], T)(F).astype(np.float32)
    V[s] = T
    V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9)
    return V, {"n_sampled": m, "fidelity": fidelity, "composed_fidelity": composed_fid}


# --------------------------------------------------------------------------- #
# Relevance graph
# --------------------------------------------------------------------------- #
def _topn_per_row(R: sp.csr_matrix, n: Optional[int]) -> sp.csr_matrix:
    """Keep the n largest entries of each row (all if n is None)."""
    R = R.tocsr()
    R.eliminate_zeros()
    if n is None:
        return R
    rows = np.repeat(np.arange(R.shape[0]), np.diff(R.indptr))
    order = np.lexsort((-R.data, rows))  # by row, then descending value
    rank = np.empty_like(order)
    # position within row after sorting
    start = R.indptr[rows[order]]
    rank[order] = np.arange(len(order)) - start
    keep = rank < n
    return sp.csr_matrix((R.data[keep], (rows[keep], R.indices[keep])), shape=R.shape)


def occurrence_relevance(chunk_term: sp.csr_matrix, chunk_vecs: np.ndarray, cand_emb: np.ndarray,
                         chunk_owner: np.ndarray, n_docs: int, nnz_block: int = 200_000,
                         loo_weights: Optional[sp.csr_matrix] = None,
                         loo_norms: Optional[np.ndarray] = None) -> sp.csr_matrix:
    """R[d, c] = max over chunks of d that CONTAIN c of cos(chunk, c).

    Leave-one-out (loo_weights / loo_norms given, composed chunk vectors only):
    the chunk vector is v = sum_j w_j e_j, so it CONTAINS the phrase it is
    scored against - a rare phrase (large idf weight w_c) in a short chunk
    mostly agrees with itself. Leave-one-out scores c against the rest of
    its chunk instead, v - w_c e_c, in closed form from numbers already
    computed (|e_c| = 1, N = |v| before normalisation, s = cos(v, e_c)):

        cos_loo = (s N - w_c) / sqrt(N^2 - 2 w_c s N + w_c^2)

    O(1) extra work per (chunk, phrase) occurrence; a phrase that is alone
    in its chunk gets 0 (nothing else in the chunk vouches for it)."""
    C = chunk_term.tocoo()
    r, c = C.row.astype(np.int64), C.col.astype(np.int64)
    s = np.empty(len(r), dtype=np.float32)
    for i in range(0, len(r), nnz_block):
        j = slice(i, i + nnz_block)
        s[j] = np.einsum("ij,ij->i", chunk_vecs[r[j]], cand_emb[c[j]])
    if loo_weights is not None:
        W = sp.csr_matrix(loo_weights)
        w = np.asarray(W[r, c]).ravel().astype(np.float32)
        N = loo_norms[r].astype(np.float32)
        num = s * N - w
        den2 = N * N - 2.0 * w * s * N + w * w
        ok = den2 > 1e-8 * np.maximum(N * N, 1e-12)
        s = np.where(ok, num / np.sqrt(np.where(ok, den2, 1.0)), 0.0).astype(np.float32)
    n_cand = cand_emb.shape[0]
    key = chunk_owner[r] * n_cand + c
    order = np.argsort(key, kind="stable")
    key, s = key[order], s[order]
    uniq, starts = np.unique(key, return_index=True)
    best = np.maximum.reduceat(s, starts) if len(s) else s
    best = np.maximum(best, 0.0)
    return sp.csr_matrix((best, (uniq // n_cand, uniq % n_cand)), shape=(n_docs, n_cand))


def dense_relevance(chunk_vecs: np.ndarray, cand_emb: np.ndarray, chunk_owner: np.ndarray,
                    n_docs: int, n_per_doc: int, block_docs: int = 1024,
                    cand_weight: Optional[np.ndarray] = None) -> sp.csr_matrix:
    """Membership-style relevance (every candidate vs every chunk, max over a
    document's chunks), keeping only each document's top-n_per_doc."""
    first = np.searchsorted(chunk_owner, np.arange(n_docs + 1), side="left")
    n_cand = cand_emb.shape[0]
    n_eff = min(n_per_doc, n_cand)
    rows, cols, vals = [], [], []
    for d0 in range(0, n_docs, block_docs):
        d1 = min(n_docs, d0 + block_docs)
        c0, c1 = first[d0], first[d1]
        sims = chunk_vecs[c0:c1] @ cand_emb.T
        sims = np.maximum.reduceat(sims, first[d0:d1] - c0, axis=0)  # (docs_block, n_cand)
        if cand_weight is not None:
            sims = np.maximum(sims, 0.0) * cand_weight[None, :]
        top = np.argpartition(sims, -n_eff, axis=1)[:, -n_eff:]
        rows.append(np.repeat(np.arange(d0, d1), n_eff))
        cols.append(top.ravel())
        vals.append(np.take_along_axis(sims, top, axis=1).ravel())
    vals = np.maximum(np.concatenate(vals), 0.0)
    return sp.csr_matrix((vals, (np.concatenate(rows), np.concatenate(cols))), shape=(n_docs, n_cand))


def name_like_phrases(documents: Sequence[str], candidates: Sequence[str], threshold: float = 0.7,
                      min_count: int = 5) -> set:
    """Heuristic proper-name detector (no tagger needed): a token is name-like
    if, among its occurrences NOT at a sentence start, at least ``threshold``
    are capitalised. A candidate phrase is returned if any of its tokens is
    name-like (catches "dorothea", "lady mary", "london", "god").
    Linear in corpus size; ~1 s per million words."""
    tok = re.compile(r"[A-Za-z][A-Za-z\-]+")
    cap, tot = Counter(), Counter()
    for doc in documents:
        prev_end = 0
        for m in tok.finditer(doc):
            w = m.group(0)
            gap = doc[prev_end:m.start()]
            prev_end = m.end()
            if (m.start() == 0 or re.search(r"[.!?:;\"'\u201c\u2018]\s*$", gap)):
                continue  # sentence-initial or after quote: capitalisation uninformative
            lw = w.lower()
            tot[lw] += 1
            if w[0].isupper():
                cap[lw] += 1
    namey = {w for w, n in tot.items() if n >= min_count and cap[w] / n >= threshold}
    return {c for c in candidates if any(t in namey for t in c.split())}


# --------------------------------------------------------------------------- #
# Theme-level coverage (coverage_unit="theme")
# --------------------------------------------------------------------------- #
def cluster_documents(chunk_vecs: np.ndarray, chunk_owner: np.ndarray, n_docs: int,
                      n_themes: int, seed: int = 0) -> np.ndarray:
    """k-means over document vectors (L2-normalised sum of a document's chunk
    vectors). MiniBatchKMeans above 20k documents. Returns a label per doc."""
    from sklearn.cluster import KMeans, MiniBatchKMeans
    A = sp.csr_matrix((np.ones(len(chunk_owner), dtype=np.float32),
                       (chunk_owner, np.arange(len(chunk_owner)))), shape=(n_docs, len(chunk_owner)))
    Dv = np.asarray(A @ chunk_vecs, dtype=np.float32)
    nrm = np.linalg.norm(Dv, axis=1, keepdims=True)
    nrm[nrm == 0] = 1.0
    Dv /= nrm
    n_themes = max(1, min(n_themes, n_docs))
    if n_docs > 20000:
        km = MiniBatchKMeans(n_clusters=n_themes, random_state=seed, batch_size=4096, n_init=3)
    else:
        km = KMeans(n_clusters=n_themes, random_state=seed, n_init=3)
    return km.fit_predict(Dv)


def theme_relevance(R: sp.spmatrix, chunk_vecs: np.ndarray, chunk_owner: np.ndarray, n_docs: int,
                    n_themes: int, contrast: bool = True, weighting: str = "equal", seed: int = 0):
    """Aggregate the document graph R (docs x candidates) to themes.

    G[t, c] = mean_{d in t} R[d, c]  (- mean_{d not in t} R[d, c] if contrast),
    clipped at 0 and kept sparse. Returns (G, labels, theme_weights)."""
    if weighting not in ("equal", "size", "sqrt"):
        raise ValueError("theme_weighting must be 'equal', 'size' or 'sqrt'")
    labels = cluster_documents(chunk_vecs, chunk_owner, n_docs, n_themes, seed)
    M = int(labels.max()) + 1
    sizes = np.bincount(labels, minlength=M).astype(np.float64)
    A = sp.csr_matrix((np.ones(n_docs), (labels, np.arange(n_docs))), shape=(M, n_docs))
    S_in = (A @ sp.csr_matrix(R, dtype=np.float64)).tocoo()  # theme sums
    g = S_in.data / sizes[S_in.row]
    if contrast:
        total = np.asarray(R.sum(axis=0)).ravel()
        out_n = np.maximum(n_docs - sizes[S_in.row], 1.0)
        g = g - (total[S_in.col] - S_in.data) / out_n
    keep = g > 0
    G = sp.csr_matrix((g[keep], (S_in.row[keep], S_in.col[keep])), shape=(M, R.shape[1]))
    w = {"equal": np.ones(M), "size": sizes, "sqrt": np.sqrt(sizes)}[weighting]
    return G, labels, w


# --------------------------------------------------------------------------- #
# Selection: lazy greedy submodular maximisation
# --------------------------------------------------------------------------- #
def select_facility_location(R: sp.spmatrix, k: int, objective: str = "facility",
                             relevance_weight: float = 0.0, cand_emb: Optional[np.ndarray] = None,
                             redundancy_threshold: Optional[float] = None,
                             doc_weights: Optional[np.ndarray] = None,
                             candidate_names: Optional[Sequence[str]] = None) -> Tuple[List[int], List[float]]:
    """Lazy-greedy maximisation of

        F(S) = sum_d w_d * agg_d(S) + relevance_weight * sum_{c in S} sum_d w_d R[d, c]

    with agg_d = max_{c in S} R[d,c] (``"facility"``) or
    sqrt(sum_{c in S} R[d,c]) (``"concave"``).

    Works on any non-negative (docs x candidates) sparse matrix, so it can
    also re-select from relevance produced by another extractor (per-document
    KeyBERT, GSC, ...). Returns (selected candidate indices in pick order,
    marginal gains). If gains run out before k picks, the rest is filled by
    total relevance.
    """
    if objective not in ("facility", "concave"):
        raise ValueError("objective must be 'facility' or 'concave'")
    R = sp.csc_matrix(R, dtype=np.float64)
    n_docs, n_cand = R.shape
    w = np.ones(n_docs) if doc_weights is None else np.asarray(doc_weights, dtype=np.float64)
    colsum = np.asarray(R.multiply(w[:, None]).sum(axis=0)).ravel() if n_docs else np.zeros(n_cand)
    state = np.zeros(n_docs)  # current max (facility) or running sum (concave)
    k = min(k, n_cand)
    use_dedup = redundancy_threshold is not None and cand_emb is not None
    sel_emb: List[np.ndarray] = []

    def gain(i: int) -> float:
        a, b = R.indptr[i], R.indptr[i + 1]
        rows, vals = R.indices[a:b], R.data[a:b]
        cur = state[rows]
        if objective == "facility":
            g = np.maximum(vals - cur, 0.0)
        else:
            g = np.sqrt(cur + vals) - np.sqrt(cur)
        return float((w[rows] * g).sum()) + relevance_weight * colsum[i]

    init = colsum * (1.0 + relevance_weight) if objective == "facility" else None
    if init is None:
        init = np.array([gain(i) for i in range(n_cand)])
    heap = [(-g, i) for i, g in enumerate(init) if g > 0]
    heapq.heapify(heap)
    selected, gains, used = [], [], np.zeros(n_cand, dtype=bool)
    while heap and len(selected) < k:
        neg, i = heapq.heappop(heap)
        g = gain(i)
        if heap and g < -heap[0][0] - 1e-12:
            if g > 0:
                heapq.heappush(heap, (-g, i))
            continue
        if g <= 0:
            break
        if use_dedup and sel_emb:
            if float(np.max(np.stack(sel_emb) @ cand_emb[i])) > redundancy_threshold:
                used[i] = True
                continue
        if candidate_names is not None and selected and any(
                candidate_names[i] in candidate_names[j] or candidate_names[j] in candidate_names[i] for j in selected):
            used[i] = True     # substring dedup ("anxiety" vs "anxiety attack"), opt-in
            continue
        a, b = R.indptr[i], R.indptr[i + 1]
        rows, vals = R.indices[a:b], R.data[a:b]
        if objective == "facility":
            state[rows] = np.maximum(state[rows], vals)
        else:
            state[rows] += vals
        selected.append(i); gains.append(g); used[i] = True
        if use_dedup:
            sel_emb.append(cand_emb[i])
    if len(selected) < k:  # coverage saturated: fill by total relevance
        for i in np.argsort(-colsum):
            if len(selected) >= k:
                break
            if not used[i]:
                if use_dedup and sel_emb and float(np.max(np.stack(sel_emb) @ cand_emb[i])) > redundancy_threshold:
                    continue
                if candidate_names is not None and any(
                        candidate_names[i] in candidate_names[j] or candidate_names[j] in candidate_names[i]
                        for j in selected):
                    continue
                selected.append(int(i)); gains.append(0.0); used[i] = True
                if use_dedup:
                    sel_emb.append(cand_emb[i])
    return selected, gains


def select_pool_dedup(
    R: sp.spmatrix, cand_emb: np.ndarray, min_anchor_df: int = 2,
    max_anchor_df_ratio: float = 0.4, dedup_threshold: float = 0.85,
    n_keyphrases: Optional[int] = None,
) -> Tuple[List[int], np.ndarray]:
    """Per-document pooling + frequency filter + greedy semantic dedup -
    the ORIGINAL (pre-FLaKE) per-document-KeyBERT anchor-selection mechanism
    (keyphrase_anchored_tm/topic_model.py's Step 3/4b), applied here to
    FLaKE's own per-document top-N relevance graph `R` instead of to real
    per-document KeyBERT output - so it costs nothing extra to compute (R is
    already built as a side effect of FLaKE's normal pipeline; no second
    transformer pass over documents).

    Why this exists: a direct empirical comparison (20 Newsgroups, KATM-FLaKE
    experiments) found per-document KeyBERT on chunked documents beats
    FLaKE's own `select_facility_location` on every downstream clustering
    metric (NMI .355-.366 vs FLaKE's best .336), and neither FLaKE's total
    budget (`n_keyphrases` 1000-10000) nor its per-document graph width
    (`n_per_doc` 3-100) nor its selection objective (`objective="concave"`)
    closed that gap when swept directly. The remaining difference is the
    SELECTION MECHANISM itself:

    - `select_facility_location` (FLaKE's own, "facility" objective) is a
      GLOBAL coverage-maximizing greedy selection: once a document is
      "served" (has one adequate anchor), a second, more precise anchor for
      the SAME document earns zero marginal credit under the hard max()
      objective, no matter how much more precisely it represents that
      document - the objective only pays for reaching previously-unserved
      documents. This systematically starves anchors for documents whose
      topic happens to overlap enough with a larger neighboring theme to
      already look "served" by that theme's anchor (confirmed directly: AG's
      Sci/Tech class and multiple 20NG classes each had 5-15x fewer
      corpus-distinctive anchors survive than their raw document counts
      would suggest, and this held at every budget/width/objective tested).
    - `select_pool_dedup` (this function) has NO global coverage objective
      at all - every document's own top-N nominations (R's existing
      per-document top-N pattern) count equally regardless of whether other
      documents are already "served", so a niche class's own best anchors
      are never discarded just because some larger neighboring theme
      happens to loosely cover the same documents too. The only pruning is
      local: (a) a plain document-frequency band (drop a phrase nominated by
      too few or too many documents' own top-N) and (b) greedy semantic
      dedup in doc-frequency order (a phrase is dropped if it's too close in
      embedding space to an already-kept, more common phrase) - the same
      two-step filter the original per-document KATM pipeline already uses,
      ported here unchanged.

    Trade-off this makes deliberately: unlike facility location, this has NO
    document-coverage guarantee and no fixed output size - the anchor count
    emerges from the corpus (thousands, not FLaKE's usual low-thousands
    budget) rather than being chosen by the caller, exactly like real
    per-document KeyBERT's own anchor count is emergent. `n_keyphrases`
    here is only an optional cap (truncate to the top-`n_keyphrases` by
    document frequency after dedup) for safety against downstream
    GMM/k-means memory/time blowing up on a very large corpus - pass None
    (or a large number) to see the true, uncapped count.

    Args:
        R: sparse (n_docs, n_candidates) relevance graph, already restricted
            to each document's own top-N (i.e. exactly the graph FLaKE
            builds before `select_facility_location` - `occurrence_relevance`
            /`dense_relevance` + `_topn_per_row`, or the combined hybrid
            graph when relevance="hybrid").
        cand_emb: (n_candidates, D) candidate embeddings, row-aligned with
            R's columns. Need not be pre-normalized (normalized here).
        min_anchor_df: drop a candidate nominated by fewer than this many
            documents' own top-N. Same meaning/scale as KATM's own
            `min_anchor_df` (an absolute document count), not FLaKE's
            candidate-generation `min_df` (which counts raw occurrence
            anywhere in the text, a different and looser notion of
            frequency than "was this one of a document's best few matches").
        max_anchor_df_ratio: drop a candidate nominated by more than this
            fraction of all documents (same meaning as KATM's own
            `max_anchor_df_ratio` - removes ubiquitous, non-distinctive
            phrases).
        dedup_threshold: cosine similarity above which a candidate is
            dropped as a near-duplicate of an already-kept, more-common
            candidate (processed in document-frequency order, so common
            phrases are kept as seeds and rarer near-synonyms are the ones
            dropped - identical logic to KATM's own `_greedy_dedup`).
        n_keyphrases: optional cap on the final count (top-N by document
            frequency, post-dedup). None = no cap, return everything that
            survives the df band + dedup.

    Returns:
        (indices, doc_freq) - selected candidate indices (in keep order,
        most-nominated first) and their document-frequency counts (plays
        the same role `select_facility_location`'s `gains` does, for API
        parity - NOT a marginal gain here, just the raw nomination count).
    """
    R = sp.csr_matrix(R)
    n_docs, n_cand = R.shape
    doc_freq = np.asarray((R > 0).sum(axis=0)).ravel()
    max_df_count = max_anchor_df_ratio * n_docs if max_anchor_df_ratio else n_docs
    keep = (doc_freq >= min_anchor_df) & (doc_freq <= max_df_count)
    pool = np.where(keep)[0]
    pool = pool[np.argsort(-doc_freq[pool], kind="stable")]  # most-nominated first

    emb = cand_emb[pool].astype(np.float32, copy=True)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    emb /= norms

    kept_local: List[int] = []
    kept_emb: List[np.ndarray] = []
    for j, i in enumerate(pool):
        e = emb[j]
        if kept_emb and float(np.max(np.stack(kept_emb) @ e)) >= dedup_threshold:
            continue
        kept_local.append(int(i))
        kept_emb.append(e)
        if n_keyphrases is not None and len(kept_local) >= n_keyphrases:
            break
    return kept_local, doc_freq[kept_local]


# --------------------------------------------------------------------------- #
# End-to-end extractor
# --------------------------------------------------------------------------- #
def extract_flake_keyphrases(
    documents: Sequence[str],
    embedder=None,
    n_keyphrases: int = 500,
    ngram_range: Tuple[int, int] = (1, 2),
    language: str = "english",
    min_df: int = 2,
    max_df: float = 0.4,
    doc_encoder: str = "composed",
    relevance: str = "occurrence",
    n_per_doc: Optional[int] = 10,
    objective: str = "facility",
    relevance_weight: float = 0.0,
    redundancy_threshold: Optional[float] = None,
    chunking: str = "words",
    chunk_words: int = 150,
    remove_common_components: int = 1,
    idf_power: float = 1.0,
    sample_frac: float = 0.1,
    min_sample: int = 500,
    ridge_alpha: float = 1.0,
    seed: int = 0,
    coverage_unit: str = "document",
    exclude_phrases: Optional[Sequence[str]] = None,
    contiguous_ngrams: bool = False,
    dense_backend: str = "exact",
    max_exact_flops: float = 2e13,
    semantic_weight: float = 0.7,
    extra_stop_words: Optional[Sequence[str]] = None,
    n_themes: Optional[int] = None,
    theme_contrast: bool = True,
    theme_weighting: str = "sqrt",
    candidate_pos_filter: bool = False,
    exclude_abstract_suffixes: bool = False,
    candidate_pos=("nouns", "proper_nouns"),
    batch_size: int = 32,
    return_details: bool = False,
    doc_fit_power: float = 0.0,
    doc_fit_sample: int = 64,
    substring_dedup: bool = False,
    leave_one_out: bool = False,
    selection: str = "facility",
    anchor_min_df: int = 2,
    anchor_max_df_ratio: float = 0.4,
    anchor_dedup_threshold: float = 0.85,
):
    """Corpus-global keyphrases that are both locally salient and covering.

    Presets (see README for the 20 Newsgroups numbers behind them):

    * fast (default): ``doc_encoder="composed", relevance="occurrence",
      idf_power=1`` - no transformer pass over the corpus, linear in corpus
      size (no candidates x chunks product); ~40x faster than membership
      mode on 6k docs and the best coverage/distinctiveness on held-out data.
    * ``doc_encoder="composed", relevance="dense", idf_power=0`` - also fast,
      phrases need not occur in the document (semantic match), higher
      document coverage, somewhat more generic phrases.
    * transformer: ``doc_encoder="transformer", relevance="occurrence",
      chunking="tokenizer", idf_power=0`` - contextual chunk embeddings, same
      encoder cost as membership mode.

    * distilled (experimental, not recommended): ``doc_encoder="distilled",
      sample_frac=0.1`` - transformer on a chunk sample + ridge map from
      composed vectors; on 20NG it was no better than "composed"
      (see README, "Middle option").

    ``relevance="hybrid"``: max(occurrence score, ``semantic_weight`` x dense
    score) per (document, phrase), then top-N per document: literal matches
    keep full weight, semantic-only matches compete at a discount. (With
    weight 1 hybrid equals dense, because a phrase's dense score is never
    below its occurrence score; with 0 it equals occurrence.)
    ``dense_backend`` (for "dense"/"hybrid"): "exact" (default, original
    numpy implementation), "faiss-flat", "faiss-hnsw", "faiss-ivf" or "auto"
    (exact below ``max_exact_flops`` estimated operations, else FAISS HNSW);
    see semantic.py.

    ``contiguous_ngrams``: False (default, KATM-compatible CountVectorizer
    candidates). True = only n-grams contiguous in the original text (no
    "think meant"-style pseudo-bigrams across removed stop words); recommended
    for prose. ``extra_stop_words``: added to the stop list (e.g.
    ``common.ARCHAIC_STOPWORDS`` for 19th-century fiction).

    ``exclude_phrases``: candidates to drop before anything is scored (e.g.
    ``name_like_phrases(documents, ...)`` to keep character / place names out
    on fiction corpora). None (default) = no change.

    Coverage unit (``coverage_unit``):

    * ``"document"`` (default, unchanged behaviour): maximise
      sum_d max_{c in S} R[d, c] - every document counts once, so large
      themes can absorb several picks before small themes get one.
    * ``"theme"``: first cluster documents into ``n_themes`` groups (default
      2 x ``n_keyphrases``) with k-means on their chunk vectors, then maximise
      sum_t w_t max_{c in S} G[t, c], where G[t, c] is the mean relevance of
      c over theme t's documents (minus its mean over all other documents
      when ``theme_contrast=True``, so phrases common everywhere score ~0).
      ``theme_weighting``: ``"sqrt"`` (default, w_t = sqrt(theme size)),
      ``"equal"`` (w_t = 1) or ``"size"``. Meant for small budgets (K ~ 10-50)
      where it spreads picks across themes; on 20NG K=10/20 it covered 1-2
      more classes than "document" (see README section 5). Results depend on
      the k-means ``seed``. Cost: one k-means over document vectors.

    ``idf_power`` (beta >= 0) multiplies relevance by (idf/max idf)^beta before
    the per-document top-N: higher = more distinctive phrases, lower document
    coverage. ``remove_common_components`` only affects ``doc_encoder="composed"``.

    Fit to the whole collection (``doc_fit_power`` gamma >= 0, default 0 = off):
    every candidate's relevance column is multiplied by max(0, cos(phrase, D))^gamma,
    where D is the mean transformer embedding of ``doc_fit_sample`` chunks spread
    evenly over the input. Coverage then only pays for phrases that also express what
    the collection as a whole is about. It is a column re-weighting, so the objective stays
    monotone submodular (lazy greedy and its guarantee are unchanged). Meant for ONE
    document split into chunks (see ``extract_flake_document``), where plain coverage
    rewards words that occur in every chunk ("feel", "want") and idf over the chunks
    punishes the document's own topic. Cost: one transformer pass over
    ``doc_fit_sample`` chunks. ``substring_dedup``: skip a phrase that contains, or is
    contained in, an already selected phrase.

    ``leave_one_out`` (default False = unchanged; only with ``doc_encoder="composed"`` and
    ``relevance="occurrence"``/``"hybrid"``): score each phrase against its chunk vector MINUS
    its own contribution. The composed chunk vector is built from the very phrases it is
    compared with, so a rare phrase (large idf weight) in a short chunk largely agrees with
    itself - typos, dialect forms, OCR debris and one-off names win their documents' top-N
    without any semantic support from the rest of the text. The correction is closed-form
    from numbers already computed (see ``occurrence_relevance``), so it costs no transformer
    call and O(1) per occurrence.

    ``selection``: ``"facility"`` (default, unchanged) uses
    ``select_facility_location`` as always. ``"pool_dedup"`` instead uses
    ``select_pool_dedup`` - the original per-document-KeyBERT anchor-
    selection mechanism (document-frequency band + greedy semantic dedup,
    no coverage objective) applied to this same cheap relevance graph - see
    ``select_pool_dedup``'s own docstring for why this exists and when it
    beats facility location. ``n_keyphrases`` becomes an optional cap rather
    than an exact budget in this mode (the true anchor count is emergent -
    pass a large number to see it uncapped). ``anchor_min_df``/
    ``anchor_max_df_ratio``/``anchor_dedup_threshold`` are only used by
    ``"pool_dedup"`` (distinct from this function's own candidate-generation
    ``min_df``/``max_df``, which count raw corpus occurrence rather than
    "was this one of a document's own top-N matches").

    Returns ``List[str]`` (pick order), or ``(List[str], dict)`` with timings,
    the relevance graph and marginal gains when ``return_details=True``.
    """
    if doc_encoder not in ("composed", "transformer", "distilled"):
        raise ValueError("doc_encoder must be 'composed', 'transformer' or 'distilled'")
    if relevance not in ("occurrence", "dense", "hybrid"):
        raise ValueError("relevance must be 'occurrence', 'dense' or 'hybrid'")
    if chunking not in ("words", "tokenizer"):
        raise ValueError("chunking must be 'words' or 'tokenizer'")
    if coverage_unit not in ("document", "theme"):
        raise ValueError("coverage_unit must be 'document' or 'theme'")
    if selection not in ("facility", "pool_dedup"):
        raise ValueError("selection must be 'facility' or 'pool_dedup'")
    documents = list(documents)
    n_docs = len(documents)
    t = {}
    t0 = time.perf_counter()
    candidates, cv = build_candidates(documents, ngram_range, language, min_df, max_df,
                                      candidate_pos_filter, exclude_abstract_suffixes,
                                      contiguous=contiguous_ngrams, extra_stop_words=extra_stop_words,
                                      pos=candidate_pos)
    if candidates and exclude_phrases:
        drop = set(exclude_phrases)
        candidates = [c for c in candidates if c not in drop]
        if candidates:
            cv.set_params(vocabulary=candidates)
            cv.fit(documents[:1])
    if not candidates:
        return ([], {}) if return_details else []
    t["candidates"] = time.perf_counter() - t0

    emb = as_embedder(embedder)
    t0 = time.perf_counter()
    if chunking == "tokenizer":
        st = getattr(emb, "_model", None)
        if st is None or not hasattr(st, "tokenizer"):
            raise ValueError(
                'chunking="tokenizer" needs a sentence-transformers embedder (one exposing '
                '_model.tokenizer); a static model has none - use chunking="words".')
        mt = getattr(st, "max_seq_length", 256) or 256
        chunker = lambda x: chunk_text_for_embedding(x, st.tokenizer, mt)
    else:
        chunker = lambda x: chunk_text_by_words(x, chunk_words)
    chunks, owner, _ = chunk_corpus(documents, chunker)
    chunk_term = cv.transform(chunks).tocsr()
    t["chunking"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    cand_emb = np.asarray(emb.encode(candidates, batch_size=64), dtype=np.float32)
    t["embed_candidates"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    score_emb = cand_emb
    if doc_encoder == "composed" and remove_common_components:
        score_emb = remove_common_directions(cand_emb, remove_common_components)
    # document frequency at the document level (same df the gate used)
    chunk_rows = np.repeat(np.arange(chunk_term.shape[0]), np.diff(chunk_term.indptr))
    doc_term = sp.csr_matrix((np.ones(chunk_term.nnz, dtype=np.float32), (owner[chunk_rows], chunk_term.indices)),
                             shape=(n_docs, len(candidates)))
    doc_freq = np.asarray((doc_term > 0).sum(axis=0)).ravel()
    distill_info = None
    if doc_encoder == "transformer":
        chunk_vecs = np.asarray(emb.encode(chunks, batch_size=batch_size), dtype=np.float32)
    elif doc_encoder == "distilled":
        chunk_vecs, distill_info = distilled_chunk_vectors(
            chunks, chunk_term, cand_emb, doc_freq, n_docs, emb, sample_frac, min_sample,
            ridge_alpha, seed, batch_size)
    else:
        if leave_one_out:
            chunk_vecs, loo_W, loo_N = composed_chunk_vectors(chunk_term, score_emb, doc_freq, n_docs,
                                                              return_parts=True)
        else:
            chunk_vecs = composed_chunk_vectors(chunk_term, score_emb, doc_freq, n_docs)
    t["embed_chunks"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    cand_weight = None
    if idf_power:
        idf = np.log((1.0 + n_docs) / (1.0 + doc_freq)) + 1.0
        cand_weight = ((idf / idf.max()) ** idf_power).astype(np.float32)
    dense_used = None
    graphs = []
    if relevance in ("occurrence", "hybrid"):
        if leave_one_out and doc_encoder == "composed":
            R = occurrence_relevance(chunk_term, chunk_vecs, score_emb, owner, n_docs,
                                     loo_weights=loo_W, loo_norms=loo_N)
        else:
            R = occurrence_relevance(chunk_term, chunk_vecs, score_emb, owner, n_docs)
        if cand_weight is not None:
            R = (R @ sp.diags(cand_weight)).tocsr()
        graphs.append(_topn_per_row(R, n_per_doc))
    if relevance in ("dense", "hybrid"):
        from .semantic import SemanticIndex, choose_backend, semantic_relevance
        dense_used = dense_backend
        if dense_used == "auto":
            dense_used = choose_backend(len(chunks), len(candidates), score_emb.shape[1], max_exact_flops)
        if dense_used == "exact":   # original implementation, unchanged
            graphs.append(dense_relevance(chunk_vecs, score_emb, owner, n_docs, n_per_doc or 10,
                                          cand_weight=cand_weight))
        else:
            index = SemanticIndex(score_emb, dense_used)
            graphs.append(semantic_relevance(chunk_vecs, owner, n_docs, index, n_per_doc or 10,
                                             weight=cand_weight))
    if len(graphs) == 1:
        R = graphs[0]
    else:
        from .semantic import combine_max
        R = _topn_per_row(combine_max(graphs[0], graphs[1] * semantic_weight), n_per_doc or 10)
    doc_fit = None
    if doc_fit_power:
        if doc_encoder == "transformer":
            D = chunk_vecs.mean(axis=0)
        else:
            pick = np.unique(np.linspace(0, len(chunks) - 1, min(doc_fit_sample, len(chunks))).round().astype(int))
            D = np.asarray(emb.encode([chunks[j] for j in pick], batch_size=batch_size), dtype=np.float32).mean(axis=0)
        D = D / (np.linalg.norm(D) + 1e-9)
        ce = cand_emb / (np.linalg.norm(cand_emb, axis=1, keepdims=True) + 1e-9)
        doc_fit = np.maximum(ce @ D, 0.0)
        R = (sp.csr_matrix(R) @ sp.diags((doc_fit ** doc_fit_power).astype(np.float32))).tocsr()
    t["relevance_graph"] = time.perf_counter() - t0

    theme_info = None
    t0 = time.perf_counter()
    if selection == "pool_dedup":
        if coverage_unit != "document":
            raise ValueError("selection='pool_dedup' only supports coverage_unit='document'")
        idx, gains = select_pool_dedup(R, cand_emb, anchor_min_df, anchor_max_df_ratio,
                                       anchor_dedup_threshold, n_keyphrases)
    elif coverage_unit == "document":
        idx, gains = select_facility_location(R, n_keyphrases, objective, relevance_weight,
                                              cand_emb, redundancy_threshold,
                                              candidate_names=candidates if substring_dedup else None)
    else:
        G, theme_labels, theme_w = theme_relevance(
            R, chunk_vecs, owner, n_docs, n_themes or 2 * n_keyphrases, theme_contrast,
            theme_weighting, seed)
        idx, gains = select_facility_location(G, n_keyphrases, objective, relevance_weight,
                                              cand_emb, redundancy_threshold, doc_weights=theme_w,
                                              candidate_names=candidates if substring_dedup else None)
        theme_info = {"labels": theme_labels, "relevance": G, "weights": theme_w}
    t["selection"] = time.perf_counter() - t0
    phrases = [candidates[i] for i in idx]
    if not return_details:
        return phrases
    served = np.asarray(R[:, idx].max(axis=1).todense()).ravel() > 0 if idx else np.zeros(n_docs, bool)
    return phrases, {
        "indices": idx, "gains": gains, "candidates": candidates, "relevance": R,
        "candidate_embeddings": cand_emb, "n_chunks": len(chunks), "timings": t,
        "doc_coverage": float(served.mean()), "distill": distill_info, "themes": theme_info,
        "dense_backend": dense_used, "doc_fit": doc_fit,
    }


def extract_flake_document(text: str, embedder=None, n_keyphrases: int = 10, chunk_words: int = 150,
                           doc_fit_power: float = 3.0, redundancy_threshold: Optional[float] = 0.7,
                           substring_dedup: bool = True, idf_power: float = 1.0, min_df: int = 2,
                           max_df: float = 0.95, contiguous_ngrams: bool = True, doc_fit_sample: int = 64,
                           **kwargs):
    """FLaKE for a SINGLE document: keyphrases that cover the document's parts AND fit the
    document as a whole.

    The text is cut into ``chunk_words``-word chunks, which play the role of FLaKE's
    documents (coverage units). ``doc_fit_power`` gates every phrase by its fit to the whole
    document (see extract_flake_keyphrases); ``redundancy_threshold`` and
    ``substring_dedup`` stop near-synonyms ("anxiety attack", "anxiety attacks", "bad
    anxiety") from filling the budget. Defaults chosen on SOTU 2002/2009/2018 and r/anxiety,
    r/depression, r/bipolar (see README "Single-document mode").
    """
    from .common import chunk_text_by_words
    chunks = chunk_text_by_words(text, chunk_words)
    if not chunks:
        return []
    return extract_flake_keyphrases(chunks, embedder, n_keyphrases=n_keyphrases, min_df=min_df, max_df=max_df,
                                    idf_power=idf_power, contiguous_ngrams=contiguous_ngrams,
                                    doc_fit_power=doc_fit_power, doc_fit_sample=doc_fit_sample,
                                    redundancy_threshold=redundancy_threshold, substring_dedup=substring_dedup,
                                    **kwargs)
