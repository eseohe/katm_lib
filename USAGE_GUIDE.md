# KATM — Complete Usage Guide

This guide walks you through every step of using the **Keyphrase Anchored Topic Modeling (KATM)** library, from cloning the repository to producing evaluated topic models.

---

## Table of Contents

1. [Prerequisites & Environment Setup](#1-prerequisites--environment-setup)
2. [Clone & Install](#2-clone--install)
3. [Prepare Your Data](#3-prepare-your-data)
4. [Run KATM — Basic Workflow](#4-run-katm--basic-workflow)
5. [Run KATM — Advanced Options](#5-run-katm--advanced-options)
6. [Compare Keyphrase Extractors](#6-compare-keyphrase-extractors)
7. [Inspect Results](#7-inspect-results)
8. [Evaluate with OCTIS Metrics](#8-evaluate-with-octis-metrics)
9. [Use Standalone Components](#9-use-standalone-components)
10. [Run the Notebooks](#10-run-the-notebooks)
11. [End-to-End Example Script](#11-end-to-end-example-script)

---

## 1. Prerequisites & Environment Setup

**Python version:** 3.9 or newer.

**Recommended:** Use a virtual environment so dependencies do not conflict with other projects.

```bash
# Create a virtual environment
python3 -m venv venv

# Activate it
# On macOS/Linux:
source venv/bin/activate
# On Windows:
venv\Scripts\activate
```

**Large dependencies** (PyTorch + transformer models) will download automatically on first use.

---

## 2. Clone & Install

```bash
# Clone from GitHub (replace with your actual repo URL)
git clone https://github.com/eseohe/katm_lib.git
cd katm_lib    # or whatever you named the repo locally

# Install all Python dependencies
pip install -r requirements.txt

# Install KATM itself in editable mode
pip install -e .
```

**What this does:**
- Installs core scientific libraries (`numpy`, `scikit-learn`, `scipy`)
- Installs deep-learning / NLP libraries (`torch`, `sentence-transformers`, `nltk`, `spacy`, `gensim`)
- Installs keyphrase extractors (`keybert`, `yake`, `rake-nltk`)
- Installs evaluation & notebook tools (`octis`, `jupyter`, `pandas`, `matplotlib`)
- Makes `katm` importable from anywhere once the environment is active

---

## 3. Prepare Your Data

### 3.1 Minimal input format

KATM expects a **list of raw text strings**, one per document:

```python
documents = [
    "The James Webb Space Telescope captured stunning infrared images of distant galaxies.",
    "NASA's Perseverance rover found organic molecules in Jezero Crater on Mars.",
    "A new quantum computing chip from IBM broke the 1000-qubit barrier.",
    "CRISPR gene editing was used to treat sickle cell disease in a landmark clinical trial.",
    "The WHO declared the end of the global health emergency for COVID-19.",
]
```

### 3.2 Loading from files

```python
import glob

# Load all .txt files from a directory
text_files = sorted(glob.glob("data/articles/*.txt"))
documents = [open(f, encoding="utf-8").read() for f in text_files]
```

### 3.3 Loading from sklearn datasets

```python
from sklearn.datasets import fetch_20newsgroups

# Fetch 20 newsgroups (no headers/footers for cleaner text)
newsgroups = fetch_20newsgroups(
    subset="train",
    categories=["sci.space", "sci.med", "comp.graphics", "rec.sport.baseball"],
    remove=("headers", "footers", "quotes"),
)
documents = newsgroups.data
labels = newsgroups.target  # ground-truth labels if you want to evaluate clustering
```

### 3.4 Grouping short posts with DocumentBuilder

If your raw data is very short (e.g., tweets, forum posts, chat messages), group them into longer documents before fitting:

```python
from katm import DocumentBuilder

# Suppose `posts` is a list of short strings
posts = ["Great match today!", "That goal was incredible", "Another win for the team"] * 100

builder = DocumentBuilder(strategy="post_group", chunk_size=5)
documents = builder.build(posts)
# Result: each "document" is 5 posts concatenated together
```

Strategies:
- `"paragraph_group"` — split on `\n\n`, group `chunk_size` paragraphs
- `"fixed_window"` — split into sentences, group `chunk_size` sentences
- `"post_group"` — group `chunk_size` raw items together

---

## 4. Run KATM — Basic Workflow

### 4.1 Import and fit

```python
from katm import KATM

# Create model with default settings
model = KATM(
    n_topics=5,            # Number of topics to discover
    n_keyphrases=10,       # Extract 10 keyphrases per document
    kp_algorithm="keybert", # Use KeyBERT for keyphrase extraction
    top_n_words=20,        # Store top 20 words per topic
)

# Fit on your corpus
model.fit(documents)
```

### 4.2 Print the topics

```python
# Pretty-print all topics with probabilities
model.print_topics(n_words=10)
```

Typical output:
```
============================================================
KATM Topics (n_topics=5)
============================================================

Topic 0:
  telescope (0.412), galaxies (0.398), infrared (0.385), webb (0.371), images (0.340)

Topic 1:
  mars (0.421), rover (0.398), crater (0.376), nasa (0.341), organic (0.312)

Topic 2:
  quantum (0.445), computing (0.423), chip (0.387), ibm (0.355), qubit (0.321)
...
============================================================
```

### 4.3 Access topics programmatically

```python
# Get top words for a specific topic
topic_0_words = model.get_topic_words(topic_id=0, n=10)
# -> [("telescope", 0.412), ("galaxies", 0.398), ...]

# Get document-topic distribution for doc index 0
doc_topics = model.get_document_topics(doc_idx=0)
# -> {0: 0.72, 2: 0.18, 1: 0.06, ...}

# All topic distributions as a numpy array
doc_topic_matrix = model.fit_transform(documents)
# -> shape: (n_documents, n_topics)
```

---

## 5. Run KATM — Advanced Options

### 5.1 Full parameter reference

```python
model = KATM(
    kp_algorithm="keybert",          # "keybert" | "rake" | "yake" | "tfidf"
    n_keyphrases=10,                 # Number of keyphrases extracted per document
    embedding_model="all-MiniLM-L6-v2",  # Sentence-transformer model name
    n_topics=10,                     # Number of GMM clusters (topics)
    soft_threshold=0.15,             # Min cosine similarity for word-topic assignment
    top_n_words=20,                  # Number of top words stored per topic
    min_df=3,                        # Min document frequency for content words
    yake_use_position=False,         # Include word-position feature in YAKE
    tfidf_ngram_range=(1, 2),        # n-gram range for TF-IDF keyphrase mode
    keybert_ngram_range=(1, 2),      # n-gram range for KeyBERT candidates
    content_words_method="tfidf",    # "tfidf" (~fast) or "spacy" (~precise)
    normalize_embeddings=False,      # L2-normalise embeddings before GMM
    anchor_dedup_threshold=None,     # None = no dedup (default); e.g. 0.85 turns on semantic anchor dedup
    min_anchor_df=2,                 # Min docs a keyphrase must appear in
    max_anchor_df_ratio=0.4,         # Max fraction of docs a phrase may appear in
    mmr_diversity=0.3,               # MMR lambda: relevance/diversity trade-off
    mmr_max_sim=0.75,                # Hard dedup cap for word-list MMR
    exclusive_assignment=False,      # Word can only be listed in its single best-matching topic
    keybert_use_mmr=False,           # Diversify KeyBERT's own per-document candidates with MMR
    keybert_diversity=0.5,           # MMR lambda for keybert_use_mmr
    language="english",              # Stopword list for keyphrase extraction
    gmm_covariance_type="full",      # GMM covariance type ("full" or "diag")
    keyphrase_scope="per_document",  # "per_document" or "global"
    n_keyphrases_total=500,          # Total anchor budget, keyphrase_scope="global" only
    global_top_k_docs=None,          # Averaging window size, keyphrase_scope="global" only
    global_ranking_mode="top_k_average",  # "top_k_average" or "membership"
    global_membership_n_per_doc=10,  # Per-doc top-N window, global_ranking_mode="membership" only
    long_document_strategy="truncate",  # "truncate", "chunk" or "chunk_extract"
    n_keyphrases_per_chunk=5,        # long_document_strategy="chunk_extract" only
    proper_noun_filter=False,        # False | True | "auto": delete corpus proper nouns before extraction
    proper_noun_threshold=0.05,      # "auto": apply if names are >= this share of tokens
    proper_noun_method="capitalization",  # "capitalization" | "spacy" (PROPN) | "ner" (entity labels)
    proper_noun_ner_labels=("PERSON", "GPE", "ORG"),  # method="ner" only; any spaCy entity labels
    proper_noun_min_count=3,         # min capitalised/PROPN occurrences to count as a name
    proper_noun_min_ratio=0.8,       # min capitalised/PROPN share of a word's occurrences
    proper_nouns_extra=None,         # names to always remove (e.g. lower-case social-media spellings)
    proper_nouns_keep=None,          # words never to remove
    nonword_filter=False,            # True: remove non-words (dialect, foreign, archaic, OCR junk, 1-doc tokens) before extraction
    nonword_min_docs=2,              # a token must occur in >= this many documents to be kept
    nonword_keep=None,               # words always kept (dictionary gaps, domain terms)
    nonword_drop=None,               # words always removed
    nonword_lexicon=None,            # extra valid words (iterable or path); required for non-English languages
    compute_doc_topic_probs=False,   # Populate doc_topic_probs_ during fit() (costly; see 7.2)
    lemma_dedup=False,               # Exclude same-lemma words within one topic's word list
    centroid_mode="mean",            # "mean" | "max" | "top_k_anchors" | "blend"
    centroid_blend_alpha=0.5,        # centroid_mode="blend" only
    centroid_top_k=3,                # centroid_mode="top_k_anchors" only
    keyphrase_pos_filter=False,      # POS filter on the anchors: True/False ...
    keyphrase_pos=["nouns", "proper_nouns"],  # ... and which parts of speech to keep
    content_pos_filter=False,        # POS filter on the topic words: True/False ...
    content_pos=["nouns", "adjectives", "verbs"],  # ... and which parts of speech to keep
    language="english",              # "english" | "german" | "french" (or en/de/fr); picks the spaCy model
    exclude_abstract_suffixes=False, # German-only, needs keyphrase_pos_filter=True
    contextual_anchor_embedding=False,  # Embed anchors from real occurrences, not bare strings
    contextual_max_occurrences=20,   # contextual_anchor_embedding=True only
    discard_hub_clusters=False,      # Overcluster and discard the generic-residue component(s)
    hub_overcluster_k=5,             # discard_hub_clusters=True only
)
```

### 5.2 When to change parameters

| Parameter | Change when... |
|---|---|
| `kp_algorithm` | KeyBERT is slow on large corpora → try `"rake"` or `"tfidf"` for speed. |
| `n_keyphrases` | Short documents → reduce to 3-5. Long documents → increase to 20-30. |
| `embedding_model` | Need better quality → `"all-mpnet-base-v2"` (slower). Need speed → `"all-MiniLM-L6-v2"` (default). |
| `n_topics` | More topics = finer granularity. Use domain knowledge or grid-search with coherence metrics. |
| `min_df` | Small corpus (<100 docs) → reduce to 1-2. Large corpus (>10k) → increase to 5-10. |
| `content_words_method` | Need speed → `"tfidf"` (default). Need linguistic precision → `"spacy"` (requires `en_core_web_sm`). |
| `anchor_dedup_threshold` | Off by default (`None`). Set e.g. 0.85 to dedup near-duplicate anchors; lower (0.80) is stricter, higher (0.90) looser. |
| `normalize_embeddings` | Enable when documents and keyphrases have very different lengths (improves GMM robustness). |
| `centroid_mode` | A topic mixes a tight, repetitive anchor subgroup with a scattered one and the word list underrepresents the scattered subgroup → try `"max"`, `"top_k_anchors"`, or `"blend"` instead of `"mean"`. |
| `lemma_dedup` | A topic's word list shows near-duplicate inflections of the same word (e.g. "running"/"run") that `mmr_max_sim` didn't catch. |
| `keyphrase_pos_filter=True` (+ `keyphrase_pos`) | Topics look like grammatical/register clusters (all speech verbs, all reproach words) instead of subject-matter clusters. |
| `content_pos_filter=True` (+ `content_pos`) | Same symptom, but in the displayed word list — keep only the parts of speech you name (e.g. `["nouns", "adjectives"]`). |
| `contextual_anchor_embedding` | Two semantically unrelated anchors merge into one topic because a short polysemous phrase (e.g. a character's nickname) embeds toward its generic dictionary sense instead of how it's actually used in your corpus. |
| `discard_hub_clusters` | One topic is a generic catch-all of leftover words ("thing", "way", "good", "course"...) with no clear subject — common on literary/narrative prose. |

### 5.3 Global keyphrase extraction (`keyphrase_scope="global"`)

By default (`keyphrase_scope="per_document"`), `kp_algorithm="keybert"` runs
KeyBERT once per document and pools the results. `keyphrase_scope="global"`
instead builds one shared candidate vocabulary for the whole corpus (via
`CountVectorizer`, already filtered by `min_anchor_df`/`max_anchor_df_ratio`)
and ranks it once against every document — each unique candidate is embedded
once rather than once per document it appears in, typically 2.5-3.5x faster
on medium/large corpora. Only affects `kp_algorithm="keybert"`; other
algorithms ignore it.

```python
model = KATM(
    n_topics=10,
    kp_algorithm="keybert",
    keyphrase_scope="global",
    n_keyphrases_total=500,      # total anchor budget for the whole corpus
    global_ranking_mode="top_k_average",  # or "membership"
)
model.fit(documents)
```

- `n_keyphrases_total` replaces `n_keyphrases` as the budget in this mode —
  there's no single best value; it's cheap to sweep since candidates
  already surviving the frequency filter are nearly free to rank.
- `global_ranking_mode="membership"` ranks candidates by how many
  documents' own top-N they appear in (a vote count) instead of averaging
  similarity across a fixed window of `global_top_k_docs` documents. Worth
  trying when your corpus has a narrow-but-real subtopic (e.g. a specific
  medication or model name) that `"top_k_average"` under-serves because too
  few documents mention it to fill the averaging window without dilution.
- Because the anchor pool here is `n_keyphrases_total` words rather than a
  per-document-dedup pool, it's often much larger — consider
  `gmm_covariance_type="diag"` alongside it (see 5.1) if `GMMTopicClusterer`
  numerics look unstable (e.g. `topics_` empty, or extreme BIC/AIC values).

`long_document_strategy="chunk"` (works with either scope) fixes a related
issue: KeyBERT/global-mode ranking by default scores each document against
one whole-document embedding, which `sentence-transformers` silently
truncates at the model's `max_seq_length` (256 tokens for
`all-MiniLM-L6-v2`). `"chunk"` splits any document exceeding that limit into
sentence-packed chunks and scores by the maximum similarity across a
document's own chunks instead — a no-op for documents that already fit, so
it's a strict fix rather than a behavior change for short-document corpora.

`long_document_strategy="chunk_extract"` (`kp_algorithm="keybert"`,
`keyphrase_scope="per_document"` only) goes one step further: it splits each
document into the same chunks but extracts keyphrases from **each chunk
separately** — candidates are that chunk's own n-grams, ranked against that
chunk's embedding, top `n_keyphrases_per_chunk` kept (MMR if
`keybert_use_mmr`) — and takes the union across the document's chunks. A
document that fits in one chunk therefore gets `n_keyphrases_per_chunk`
phrases (not `n_keyphrases`), and a long document gets up to
`n_keyphrases_per_chunk × n_chunks`, so the anchor pool grows with document
length.

```python
model = KATM(n_topics=20, kp_algorithm="keybert",
             long_document_strategy="chunk_extract", n_keyphrases_per_chunk=5)
```

Testbed result (raw 20 Newsgroups test split, 7,317 documents, 24% longer than
256 tokens, K=20, GMM, one run each; not re-run in this library):

| `long_document_strategy` | anchors | coherence | NMI | purity |
|---|---|---|---|---|
| `"truncate"` | 4,968 | 0.4426 | 0.488 | 0.507 |
| `"chunk"` | 4,889 | 0.4348 | 0.476 | 0.462 |
| `"chunk_extract"`, `n_keyphrases_per_chunk=5` | 3,915 | 0.4712 | 0.496 | 0.508 |
| `"chunk_extract"`, `n_keyphrases_per_chunk=3` | 2,192 | 0.4587 | 0.467 | 0.471 |

`chunk_extract` with 5 per chunk had the best coherence and NMI here, with
fewer anchors than `"truncate"`. The differences in NMI and purity are small
for a single run, so compare on your own corpus. With 3 per chunk the anchor
pool shrinks enough to cost NMI.

### 5.4 Restricting to grammatical classes (`keyphrase_pos_filter`, `content_pos_filter`)

Every part-of-speech filter in KATM follows one pattern: a **True/False switch**
and a separate **list of the parts of speech to keep**.

| Filters | Switch | Parts of speech to keep (default) |
|---|---|---|
| anchors (candidate keyphrases) | `keyphrase_pos_filter` | `keyphrase_pos` (`["nouns", "proper_nouns"]`) |
| topic words | `content_pos_filter` | `content_pos` (`["nouns", "adjectives", "verbs"]`) |

`*_pos` takes spaCy universal POS tags (`NOUN`, `PROPN`, `VERB`, `AUX`, `ADJ`, `ADV`,
`NUM`, `PRON`, `DET`, `ADP`, `CCONJ`, `SCONJ`, `PART`, `INTJ`, `SYM`, `X`) in any case, or
plain aliases (`"nouns"`, `"proper_nouns"`, `"verbs"`, `"adjectives"`, `"adverbs"`, …), as a
string or a list: `"nouns"`, `["nouns", "adjectives"]`, `"NOUN,VERB"`. spaCy maps the
English, German and French tagsets onto the same universal tags, so one specification
works for all three; `language="english" | "german" | "french"` (or `en`/`de`/`fr`) picks
the pipeline (`en_core_web_sm`, `de_core_news_sm`, `fr_core_news_sm` — install with
`python -m spacy download <model>`). The switch must be a real `True`/`False`; the old
`content_pos_filter="paper_restricted"` string is no longer accepted.

On some corpora — especially literary/narrative prose — the default broad POS set lets a
cluster form around a *grammatical register* instead of a *subject*: a topic that's just "all
speech-act verbs" or "all reproach words". The two filters target the two points where a
word can enter a topic:

```python
model = KATM(
    n_topics=5,
    language="german",
    keyphrase_pos_filter=True, keyphrase_pos="nouns",            # anchors: nouns only
    content_words_method="spacy",
    content_pos_filter=True, content_pos=["nouns", "adjectives"], # shown words: nouns and adjectives
)
model.fit(documents)
```

- `keyphrase_pos_filter=True` keeps a candidate n-gram only if its **head (last token)** has a
  part of speech in `keyphrase_pos` and it contains no stop-word, punctuation or non-alphabetic
  token — "captain" and "aeroplane" pass `keyphrase_pos="nouns"`, "quickly escaped" doesn't.
  This matters because filtering only the *displayed* words leaves the anchor pool, and
  therefore the cluster centroids, full of non-noun candidates. It applies identically to every
  `keyphrase_scope` (`per_document`, `global`, `flake`) and to `streaming=True` with the
  `keybert` algorithm (not with FLaKE streaming, which raises `NotImplementedError`). French
  puts adjectives after the noun, so for French bigrams use `["nouns", "adjectives"]`.
- `content_pos_filter=True` keeps only topic words whose part of speech is in `content_pos`.
  It needs a POS-based `content_words_method` (`"spacy"`, `"sampled_pos"`, `"type_pos"`,
  `"type_pos_templates"`); with `"tfidf"` there are no POS tags, so it warns and is ignored.
  With the switch off, the POS methods keep their own default `{NOUN, VERB, ADJ, ADV, PROPN}`.
- Other filters keep their own parameters: `proper_noun_filter` (True/False/"auto") removes
  names, `exclude_words` removes listed words, `exclude_abstract_suffixes` (German only, needs
  `keyphrase_pos_filter=True`) drops abstract -ung/-heit/-keit… heads, and, for FLaKE,
  `flake_kwargs={"exclude_names": True}` (off by default) drops name-like candidates.

The two POS filters are independent — use either alone or both.

### 5.5 Choosing `n_topics` with `select_n_topics`

KATM can pick the number of topics itself: pass `n_topics="auto"` (with
`n_topics_range=(2, 20)`, `n_topics_method="bic"|"aic"|"elbow"`, and
`n_topics_covariance_type="diag"`) and `fit()` selects k from the anchor
embeddings, overwrites `model.n_topics` with the integer chosen and keeps the
score curve in `model.n_topics_selection_scores_`. Alternatively,
`select_n_topics` is a standalone diagnostic to help you pick
that number up front: it scores a range of candidate topic counts on your own
keyphrase embeddings and returns the best one plus the full score curve,
without touching KATM at all.

```python
from katm import KeyphraseExtractor, SentenceEmbedder, select_n_topics

embedder = SentenceEmbedder()
extractor = KeyphraseExtractor(algorithm="keybert", n_keyphrases=10,
                                pretrained_model=embedder._model)
doc_keyphrases = extractor.extract(documents)
anchors = sorted({kp for kps in doc_keyphrases for kp in kps})
anchor_embeddings = embedder.encode(anchors)

best_k, scores = select_n_topics(anchor_embeddings, k_min=2, k_max=20, method="bic")
print(f"Suggested n_topics: {best_k}")

model = KATM(n_topics=best_k, ...)
model.fit(documents)
```

`method` is `"bic"` (default), `"aic"`, `"elbow"`, or `"silhouette"` — see
the function's docstring for the trade-offs. `scores` keeps every k's raw
BIC/AIC (and silhouette, if requested) for plotting or manual inspection.

### 5.6 Disambiguating polysemous anchors (`contextual_anchor_embedding`)

By default, an anchor keyphrase is embedded as a bare, isolated string — a
short polysemous word/phrase (e.g. "kitty" as a character's nickname) then
embeds toward its generic dictionary sense (a young cat) regardless of how
it's actually used in your corpus, which can merge two semantically
unrelated anchors into the same GMM topic.

```python
model = KATM(
    n_topics=5,
    contextual_anchor_embedding=True,
    contextual_max_occurrences=20,  # cap per anchor; default is usually fine
)
model.fit(documents)
```

With this on, each anchor is instead embedded from its actual occurrences
across the fitted documents (the containing sentence of each occurrence,
averaged) — letting the surrounding sentence disambiguate the sense the
same way a human reader would. Falls back to the isolated-phrase embedding
for any anchor whose exact surface form isn't found in any document
(rare). This costs an extra O(n_anchors × n_docs) substring search plus one
more `encode()` pass, so it's opt-in — turn it on when anchor quality
matters more than fit time, e.g. on literary/narrative prose where names,
nicknames, and place-name fragments are common.

### 5.7 Discarding generic-residue topics (`discard_hub_clusters`)

With a fixed `n_topics`, GMM can be forced to spend one component on a
catch-all of leftover, individually-generic anchors ("thing", "way",
"good", "course", ...) that have nowhere thematic to go — diagnosed
directly on literary prose, where that component's centroid sat at cosine
similarity 0.91 to the whole anchor pool's global mean (vs. 0.47-0.84 for
every genuinely thematic cluster in the same run). A component whose
centroid is unusually close to "the average of everything" isn't really a
topic — it's generic residue.

```python
model = KATM(
    n_topics=8,
    discard_hub_clusters=True,
    hub_overcluster_k=5,  # extra components to absorb the residue into
)
model.fit(documents)
```

With this on, the GMM fits `n_topics + hub_overcluster_k` components
instead of `n_topics`, then keeps only the `n_topics` whose centroid sits
furthest from the global mean — the overclustering gives the generic
residue its own component(s) to fall into without taking one of the real
topic slots. Anchors originally assigned to a discarded component are
reassigned to their nearest surviving centroid, not dropped, so you still
get exactly `n_topics` topics and every anchor still counts toward one.
Inspect `model._clusterer.hub_scores_` and
`model._clusterer.discarded_component_indices_` after fitting to see which
components were discarded and why.

This is opt-in and exploratory: the discovery signal (that a hub component
is generic residue, not a topic) is validated, but the net effect on
overall topic quality hasn't been independently confirmed beyond the two
novels it was diagnosed on. Particularly worth trying on literary/
narrative prose, where this failure mode was found — combine with 5.4's
`content_pos_filter=True` if you're seeing both a generic
catch-all topic and grammatical-register clustering.

### 5.9 Corpora dominated by names (`proper_noun_filter`)

On fandom, fiction and news text, anchors and topic words are often just
character or place names, so every topic reads as the same list of names (this
came up on Harry Potter Reddit). `proper_noun_filter` finds the corpus's proper
nouns from the text itself and deletes them from the documents **before**
keyphrase extraction and vocabulary building, so they can be neither anchors
nor topic words. No hand-made list is needed.

```python
model = KATM(n_topics=10, proper_noun_filter=True)             # always filter
model = KATM(n_topics=10, proper_noun_filter="auto")           # only if names are >= 5% of tokens
model = KATM(n_topics=10, proper_noun_filter=True,
             proper_nouns_extra=["hp", "snape"],               # always remove
             proper_nouns_keep=["china"])                      # never remove
model.fit(docs)
model.proper_nouns_          # the set removed (None if nothing was applied)
model.proper_noun_report_    # share of name tokens, whether applied, number of name types
```

- `proper_noun_method="capitalization"` (default): a word is a name if it is
  capitalised in at least `proper_noun_min_ratio` of its mid-sentence uses,
  counting lower-case uses against it. Suits English; useless for German, where
  every noun is capitalised. `"spacy"` uses the PROPN tag instead (needs the
  spaCy model for the language, e.g. `en_core_web_sm`). It works for English
  too, so use it if you don't want the capitalisation heuristic, and it is the
  choice for German and French.
- `proper_noun_method="ner"` uses spaCy's named-entity recogniser and removes
  only the entity types in `proper_noun_ner_labels`, so you can choose what goes:

  ```python
  KATM(proper_noun_filter=True, proper_noun_method="ner",
       proper_noun_ner_labels="PERSON")                    # character names only
  KATM(proper_noun_filter=True, proper_noun_method="ner",
       proper_noun_ner_labels=["PERSON", "GPE"])           # people and places
  ```

  Labels are case-insensitive. With English `en_core_web_sm` they are `PERSON`,
  `NORP`, `FAC`, `ORG`, `GPE`, `LOC`, `PRODUCT`, `EVENT`, `WORK_OF_ART`, `LAW`
  and `LANGUAGE`; a label the model doesn't produce raises a `ValueError`.
  NER is trained on ordinary text, so it can miss invented names (fantasy
  characters) and lower-case spellings; check `model.proper_nouns_` and top up
  with `proper_nouns_extra`.
- `"auto"` applies the filter only when names reach `proper_noun_threshold` of
  the non-stopword tokens. Measured in the testbed: fandom Reddit 0.10–0.12,
  English novels about 0.07, State of the Union about 0.07, 20 Newsgroups 0.05,
  poems 0.014, mental-health Reddit 0.002.
- Document-topic probabilities are computed on the scrubbed text. Not
  supported with `streaming=True`.
- Names that people write in lower case (common on social media) are missed by
  the capitalisation detector; add them with `proper_nouns_extra`.

---

## 6. Compare Keyphrase Extractors

```python
import time
from katm import KATM

algorithms = ["keybert", "rake", "yake", "tfidf"]

for algo in algorithms:
    print(f"\n=== {algo.upper()} ===")
    model = KATM(n_topics=5, kp_algorithm=algo, n_keyphrases=8, top_n_words=15)

    t0 = time.time()
    model.fit(documents[:100])  # subset for quick demo
    elapsed = time.time() - t0

    print(f"Fit time: {elapsed:.1f}s")
    model.print_topics(n_words=5)
```

**Typical trade-offs:**
- **KeyBERT** — Best quality, slowest (requires transformer model load)
- **RAKE** — Fast, works offline, can produce noisy short phrases
- **YAKE** — Fast, good for short documents, sensitive to boilerplate text
- **TF-IDF** — Fastest, corpus-aware (down-weights generic words via IDF), reliable on short docs

---

## 7. Inspect Results

### 7.1 Topic words

```python
for topic_id in sorted(model.topics_.keys()):
    words = model.get_topic_words(topic_id, n=10)
    print(f"Topic {topic_id}: {', '.join(w for w, _ in words)}")
```

### 7.2 Document-topic distributions

```python
import numpy as np

# For training documents — requires compute_doc_topic_probs=True at
# construction time (default False; see 5.1). With the default, this is [].
doc_topics = model.doc_topic_probs_  # list of np arrays

# For new documents — always works, regardless of compute_doc_topic_probs.
doc_topics_new = model.transform(new_documents)  # np array shape (n_new, n_topics)

# Find dominant topic per document
dominant_topics = np.argmax(doc_topics_new, axis=1)
```

`compute_doc_topic_probs=False` (the default) skips re-encoding every
training document to compute `doc_topic_probs_` — measured at ~35% of total
`fit()` time on a real 250-document corpus. Topic word lists (`topics_`) are
completely unaffected either way. Set `compute_doc_topic_probs=True` if you
need per-training-document topic assignments (e.g. OCTIS-style evaluation,
or pulling exemplar documents per topic).

### 7.3 Find documents for a topic

```python
topic_id = 0
threshold = 0.3
docs_for_topic = [
    i for i, probs in enumerate(model.doc_topic_probs_)
    if probs[topic_id] > threshold
]
print(f"Topic {topic_id} has {len(docs_for_topic)} docs above threshold {threshold}")
```

---

## 8. Evaluate with OCTIS Metrics

KATM ships with evaluation utilities compatible with [OCTIS](https://github.com/MIND-Lab/OCTIS).

```python
from katm import KATM
from katm.octis_eval import compute_metrics
from octis.dataset.dataset import Dataset

# Fit KATM
model = KATM(n_topics=10, kp_algorithm="keybert")
model.fit(documents)

# Prepare model output format for OCTIS
model_output = {
    "topics": [
        [w for w, _ in model.get_topic_words(tid, n=10)]
        for tid in sorted(model.topics_.keys())
    ],
    "topic-document-matrix": np.array(model.doc_topic_probs_).T,  # shape (n_topics, n_docs)
}

# Load OCTIS dataset (e.g., 20NG preprocessed)
dataset = Dataset()
dataset.load_custom_dataset_from_folder("path/to/20ng_octis/")

# Compute metrics
metrics = compute_metrics(model_output, dataset, topk=10)
print(metrics)
```

**Metrics returned:**
- `CV` — Coherence (c_v), highest correlation with human judgments
- `NPMI` — Normalized Pointwise Mutual Information
- `UCI` / `Umass` — Alternative coherence measures
- `TD` — Topic Diversity (fraction of unique words across topics)
- `IRBO` — Inverted Rank-Biased Overlap
- `NMI` — Normalized Mutual Information (requires ground-truth labels)
- `Purity` — Clustering purity (requires labels)
- `F1` — Micro-F1 of SVM on topic features (requires train/test split)

---

## 9. Use Standalone Components

You can use KATM's building blocks independently for custom pipelines.

### 9.1 KeyphraseExtractor

```python
from katm import KeyphraseExtractor

extractor = KeyphraseExtractor(algorithm="rake", n_keyphrases=5)
keyphrases = extractor.extract(documents)
# Returns: [["phrase1", "phrase2", ...], [...], ...]
```

### 9.2 SentenceEmbedder

```python
from katm import SentenceEmbedder

embedder = SentenceEmbedder(model_name="all-MiniLM-L6-v2")
embeddings = embedder.encode(documents, batch_size=32)
# Returns: np array shape (n_docs, 384)
```

### 9.3 GMMTopicClusterer

```python
from katm import GMMTopicClusterer
import numpy as np

clusterer = GMMTopicClusterer(n_topics=5)
embeddings = np.random.randn(100, 384)  # your embeddings
clusterer.fit(embeddings)

# Get topic probabilities
probs = clusterer.predict_proba(embeddings)  # shape (100, 5)
centroids = clusterer.cluster_centers_         # shape (5, 384)
```

### 9.4 WordTopicProjector

```python
from katm import WordTopicProjector

# Requires a fitted clusterer + embedder
projector = WordTopicProjector(clusterer=clusterer, embedder=embedder)
vocab = ["galaxy", "mars", "quantum", "gene", "vaccine", "robot", "neural",...]

topic_words = projector.project_vocabulary(
    vocab,
    min_prob=0.15,
    mmr_diversity=0.3,
)
# Returns: {0: [("quantum", 0.41), ...], 1: [("mars", 0.42), ...], ...}
```

### 9.5 DocumentBuilder

```python
from katm import DocumentBuilder

# Group short posts into coherent documents
builder = DocumentBuilder(strategy="fixed_window", chunk_size=10)
docs = builder.build(raw_texts)
```

### 9.6 Utilities

```python
from katm import clean_text, build_vocabulary, extract_content_words, strip_email_addresses

# Clean messy text
cleaned = clean_text("Some   messy\t\ntext with   extra spaces!!!")

# Strip emails before tokenization — a personal handle fragment (e.g.
# "fsspr" from fsspr@acad3.alaska.edu) can't be caught by any fixed
# stopword list once split apart by a word-token pattern.
cleaned_docs = [strip_email_addresses(doc) for doc in raw_documents]

# Build vocabulary with frequency filter
vocab = build_vocabulary(documents, min_df=3)

# Extract content words for custom projection
content_words = extract_content_words(documents, min_df=3, method="tfidf")
```

### 9.7 German and French corpora

`language="german"` or `language="french"` (passed to `KATM`, or to
`KeyphraseExtractor`/`extract_content_words` directly) select an augmented
stopword list: NLTK's own per-language list merged with spaCy's (NLTK's
short lists were found, empirically on real prose corpora, to miss common
narrative discourse words that spaCy's own list catches), plus, for
German, a stopgap list of common English/French function words that spaCy's
`de_core_news_sm` tags PROPN by default (see `utils._EXTRA_STOP_DE`'s
comment). `content_words_method="tfidf"` and `="spacy"` both use a
unicode-aware token pattern so umlauts/accents survive tokenization, and
`language="german"` additionally drops any candidate containing a non-
German-alphabet character (catches foreign-script leakage a stopword list
alone can't).

```python
model = KATM(
    n_topics=8,
    language="german",
    kp_algorithm="rake",              # or "yake"/"tfidf" - "keybert" also honors language
    content_words_method="spacy",     # required for content_pos_filter, see 5.4
    content_pos_filter=True,          # recommended for literary/narrative prose
    content_pos=["nouns", "adjectives"],
)
model.fit(german_documents)
```

`embedding_model` is independent of `language` — pick a sentence-embedding
model that actually supports the target language separately (e.g. a
multilingual or German-specific `sentence-transformers` model).

---

## 10. Run the Notebooks

The `notebooks/` directory contains 6 runnable demonstrations.

```bash
# Start Jupyter
cd notebooks
jupyter notebook

# Or use JupyterLab
jupyter lab
```

| Notebook | What you'll learn |
|---|---|
| `01_quickstart.ipynb` | Load data, fit KATM, print topics, try different extractors |
| `02_api_walkthrough.ipynb` | Every class and parameter explained with examples |
| `bbc_news_experiment.ipynb` | Multi-category news topic extraction |
| `newsgroups_experiment.ipynb` | Full 20NG with LDA baseline comparison |
| `ekphrastic_experiment.ipynb` | Literary text topic modeling with inline poetry corpus |

All notebooks use `sys.path.insert(0, '../src')` so they work out of the box without installing the package.

---

## 11. End-to-End Example Script

Save this as `run_katm.py` and run with `python run_katm.py`:

```python
"""Complete KATM pipeline from data loading to evaluation."""

import numpy as np
from sklearn.datasets import fetch_20newsgroups
from katm import KATM

# ── 1. Load data ──────────────────────────────────────────────────────────
print("Loading 20 newsgroups...")
categories = ["sci.space", "sci.med", "comp.graphics", "rec.sport.baseball"]
dataset = fetch_20newsgroups(
    subset="train",
    categories=categories,
    remove=("headers", "footers", "quotes"),
)
docs = dataset.data
labels = dataset.target
print(f"Loaded {len(docs)} documents across {len(categories)} categories")

# ── 2. Fit KATM ───────────────────────────────────────────────────────────
print("\nFitting KATM (KeyBERT)...")
model = KATM(
    n_topics=len(categories),
    kp_algorithm="keybert",
    n_keyphrases=10,
    top_n_words=15,
    min_df=2,
)
model.fit(docs)

# ── 3. Print topics ───────────────────────────────────────────────────────
print("\nDiscovered topics:")
model.print_topics(n_words=10)

# ── 4. Transform new documents ────────────────────────────────────────────
print("\nTopic distribution for first 3 documents:")
doc_probs = model.fit_transform(docs)
for i in range(3):
    topic_dist = {t: round(float(p), 3) for t, p in enumerate(doc_probs[i]) if p > 0.05}
    print(f"  Doc {i}: {topic_dist}")

# ── 5. Find dominant topic per document ───────────────────────────────────
dominant = np.argmax(doc_probs, axis=1)
print("\nDominant topic counts:", {t: int((dominant == t).sum()) for t in range(model.n_topics)})

print("\nDone!")
```

---

## Troubleshooting

| Problem | Solution |
|---|---|
| `ModuleNotFoundError: No module named 'katm'` | Run `pip install -e .` from the repo root, or add `sys.path.insert(0, 'src')` |
| `LookupError: Resource punkt not found` | NLTK data auto-downloads on first import; if it fails, run `python -m nltk.downloader punkt punkt_tab stopwords` |
| KeyBERT is very slow on first run | The sentence-transformer model downloads on first use (~80 MB). Subsequent runs are cached. |
| `spacy` content-words method fails | Run `python -m spacy download en_core_web_sm` |
| Out of memory on large corpora | Reduce `max_anchor_df_ratio` (e.g., 0.2), increase `min_anchor_df` (e.g., 5), or use `"tfidf"` / `"rake"` instead of `"keybert"` |
| Topics look generic/boilerplate | Increase `min_df`, enable `normalize_embeddings=True`, or tighten `anchor_dedup_threshold` |

---

## Next Steps

- **Tune hyperparameters:** Grid-search `n_topics`, `kp_algorithm`, and `n_keyphrases` against coherence metrics.
- **Add your own keyphrase extractor:** Subclass `KeyphraseExtractor` and implement `_extract_myalgo()`.
- **Contribute:** Extend `octis_eval.py` with new metrics, or add notebooks for your domain.
