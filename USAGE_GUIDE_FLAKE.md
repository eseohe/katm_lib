# FLaKE usage guide (built into KATM as `katm.flake`)

## 1. Choosing a configuration

```
one document?                      -> preset="document" (phrases) / "document_words" (words), fit_document
does it fit in memory?
  no                               -> fit_stream / fit_partitioned, start from preset="prose" for books
  yes
    small budget (K <= 50)?        -> preset="small_budget"
    literary text?                 -> preset="prose" (+ exclude_names=True for themes)
    need paraphrase matching?      -> preset="hybrid" (GPU/MPS) or "semantic" (cheap, generic phrases)
    rare topics matter?            -> preset="rare_topics"
    otherwise                      -> preset="default"
```

## 2. The estimator

```python
model = FLaKE(preset="default", embedder=None, **overrides)
model.fit(documents)            # returns self
model.set_params(n_keyphrases=100)
```

Fitted attributes: `keyphrases_`, `gains_`, `indices_`, `candidates_`, `candidate_embeddings_`, `keyphrase_embeddings_`, `relevance_`, `coverage_`, `timings_`, `info_` (the extractor's full details dict). If no candidate survives the document-frequency gate, `keyphrases_` is empty and the other attributes are `None`.

`score_documents()` returns each document's best relevance to any selected phrase (0 = unserved), which is how to find what the selection misses.

## 3. Options (`FLaKEConfig`)

**Candidates**

| Option | Default | Meaning |
|---|---|---|
| `n_keyphrases` | 500 | selection budget |
| `ngram_range` | (1, 2) | phrase lengths |
| `min_df`, `max_df` | 2, 0.4 | document-frequency gate (count, ratio) applied before anything is embedded |
| `contiguous_ngrams` | False | only n-grams contiguous in the text (no pseudo-bigrams across removed stop words) |
| `extra_stop_words` | None | e.g. `katm.flake.ARCHAIC_STOPWORDS` |
| `exclude_phrases` | None | candidates to drop |
| `exclude_names` | False | drop name-like phrases (capitalised mid-sentence ≥70% of the time) |
| `candidate_pos_filter` | False | keep only candidates whose head (last token) has a part of speech in `candidate_pos` |
| `candidate_pos` | `["nouns", "proper_nouns"]` | spaCy universal POS tags or aliases (`"nouns"`, `["nouns","adjectives"]`); English/German/French via `language`. Same pattern as KATM's `keyphrase_pos_filter`/`keyphrase_pos` |
| `language` | "english" | stop words / spaCy model |

**Relevance graph**

| Option | Default | Meaning |
|---|---|---|
| `doc_encoder` | "composed" | `"composed"` (no corpus transformer pass), `"transformer"`, `"distilled"` (experimental) |
| `relevance` | "occurrence" | `"occurrence"` (phrase must occur), `"dense"` (any phrase vs any chunk), `"hybrid"` (max of occurrence and `semantic_weight` × dense) |
| `n_per_doc` | 10 | each document's top-N width |
| `idf_power` | 1.0 | multiplies relevance by (idf / max idf)^β before the top-N |
| `chunking`, `chunk_words` | "words", 150 | `"tokenizer"` packs sentences to the model's `max_seq_length` |
| `remove_common_components` | 1 | SIF common-direction removal (composed only) |
| `leave_one_out` | False | score a phrase against its chunk minus its own contribution |
| `dense_backend` | "exact" | `"faiss-flat"`, `"faiss-hnsw"`, `"faiss-ivf"`, `"auto"` |

**Selection**

| Option | Default | Meaning |
|---|---|---|
| `objective` | "facility" | `"concave"` lets a document support several phrases |
| `relevance_weight` | 0.0 | adds a modular "rank high" term; large values approach a relevance-sum ranking |
| `redundancy_threshold` | None | hard cap on cosine between selected phrases |
| `substring_dedup` | False | skip a phrase containing or contained in an earlier pick |
| `coverage_unit` | "document" | `"theme"` clusters documents first (`n_themes`, `theme_contrast`, `theme_weighting`, `seed`) |
| `doc_fit_power` | 0.0 | gate phrases by fit to the whole collection (single-document mode) |
| `selection` | "facility" | `"pool_dedup"` is the experimental per-document-KeyBERT-style selection |

## 4. Recipes

**Anchors for KATM**

```python
model = FLaKE(n_keyphrases=1000, min_df=5, max_df=0.3, embedder=embedder).fit(docs)
anchors = model.keyphrases_
anchor_embeddings = model.keyphrase_embeddings_   # same model as `embedder`; no second embedding pass
```

**Literary corpus, themes not names**

```python
model = FLaKE(preset="prose", n_keyphrases=2000, exclude_names=True).fit(passages)
```

**Single document**

```python
FLaKE(preset="document", n_keyphrases=10).fit_document(text).keyphrases_
FLaKE(preset="document_words").fit_document(text).keyphrases_
```

**Re-select from another extractor's scores.** `katm.flake.select_facility_location(R, k)` accepts any non-negative documents × candidates sparse matrix (for example per-document KeyBERT scores) and returns `(indices, gains)`.

**Plan a big run**

```python
katm.flake.plan_semantic_run(n_words=1_900_000_000, n_vocab=400_000, chunks_per_second=500, budget_minutes=120)
```

## 5. Embedders

`katm.flake.Embedder(model_name="all-MiniLM-L6-v2", device=None)` wraps sentence-transformers (CUDA, then MPS, then CPU). A custom embedder needs only `encode(texts, batch_size=32) -> np.ndarray` of L2-normalised float32 rows. `doc_encoder="transformer"` and `chunking="tokenizer"` also read `embedder._model.tokenizer` and `embedder._model.max_seq_length`.

Static (Model2Vec) models: pass `embedder="model2vec:minishlab/potion-base-8M"` (or `"static:<dir>"` for a model you distilled with `model2vec.distill`), or construct `katm.flake.StaticEmbedder(...)`. Vectors are L2-normalised for you. A static model has no `_model`, so `chunking="tokenizer"` raises a `ValueError` (use word chunking), and KATM accepts it only with `keyphrase_scope="flake"`. Full model vs static: the default `doc_encoder="composed"` embeds only candidate phrases, so the encoder cost is the vocabulary either way and a static model mainly makes that step trivial; a static model with `doc_encoder="transformer"` embeds every chunk cheaply but, in the German d-prose tests, produced more junk topics than a full multilingual encoder.

## 6. Reproducibility

Everything is deterministic given the embedder, except `coverage_unit="theme"` (k-means; set `seed`) and `faiss-hnsw` / `faiss-ivf` (approximate). Streaming with `n_jobs > 1` returns the same output as `n_jobs=1`.
