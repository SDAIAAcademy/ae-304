---
course: "Retrieval and Knowledge Engineering for Language Model Systems"
code: "AE-304"
version: "2027.5.0"
deck: "day1"
day: 1
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ae-304/slides/day1.html"
---

# Retrieval and Knowledge Engineering for Language Model Systems

## Day 1: Measure and search

#### [day1#title] Measure and search

*SDAIA Academy · Retrieval and Knowledge Engineering for Language Model Systems*

Day 1

AI Engineering Track · 4 teaching days + capstone day · 4 sessions · 4 labs · AE-304

#### [day1#agenda] Measure and search

*Today*

- **Session 1 · Retrieval is measured on its own**: Judge relevance in grades, pool candidates, and score the retrieval layer apart from the answers, by language
- **Session 2 · Lexical search and Arabic text**: Inverted indexes and BM25 in SQLite, and what Arabic spelling and dialect do to word matching
- **Session 3 · Dense retrieval and embedding choice**: Multilingual embeddings, their conventions, exact and approximate indexes, and what each costs
- **Session 4 · Hybrid search and reranking**: Fuse lexical and dense rankings, rerank the top with a cross-encoder, and weigh the gain against the latency

#### [day1#course-map] The course at a glance

*Retrieval and Knowledge Engineering for Language Model Systems*

### Session 1: Retrieval is measured on its own

#### [day1#s1] Retrieval is measured on its own

*Session 1*

- Judge graded relevance against a written guideline
- Compute recall at 10, reciprocal rank and nDCG at 10
- Report retrieval quality by language and query type

Course map: Day 1 of 4, session 1 of 4

#### [day1#course-assumes] What this course assumes you know

*Refresher*

- In retrieval-augmented generation (RAG), search finds passages in a collection of documents, the corpus; the model answers from them, with citations.
- Recall is the share of relevant items that were found; precision, the share of found items that are relevant.
- An embedding is a list of numbers that stands for a text; texts close in meaning get close lists.

More depth: AE-202, AE-203.

#### [day1#university-assistant] A public university's regulations assistant answers students from 2,977 pages

*The case study for four days*

- **Regulations** in Arabic and English, amended by circulars
- **Course pages and study plans**, some scanned
- **Service guides** and news
- **An enrolment warehouse** for statistics
- Some pages are **Restricted**: staff only

- **Your role.** Retrieval engineer: you own what the model reads.
- **The decision owner.** The vice-rector wants numbers first.

#### [day1#retrieval-apart-from-answers] The answer is wrong: which layer do you fix?

*One question, two layers*

1. **Question** "How many absences before I am denied the final exam?"
2. **Retrieval** the top 5 pages
3. **Generation** the answer from them

- **Judging only answers.** A good answer can hide bad retrieval: it may come from memory, or from an outdated rule.
- **Judging retrieval.** Is the answering page in the top 10, and how high? Cheap and repeatable.

#### [day1#graded-relevance] Graded relevance: each judged page gets a grade from 0 to 3

*More than relevant or not*

| Grade | Meaning | Judged for "deadline to withdraw from a course" |
| --- | --- | --- |
| 3 | Answers it, in the query's language | Article 25: Withdrawal from a course |
| 2 | Answers it in the other language, or states the current version of the rule | Circular 2026-031, which amends Article 25 |
| 1 | On topic, does not answer | Article 26: Postponement of study |
| 0 | Not relevant, or never judged | Article 58: Transfer from another university |

> **Write the guideline first.** Judges who share one disagree less.

#### [day1#pooling] Nobody can judge 2,977 pages for every query

*Which pages get judged*

1. **1 · Run several systems** by words, by meaning, anything you have
2. **2 · Take each one's top results** merged without duplicates: the pool
3. **3 · Judge the pool** unjudged pages count as not relevant

**396** judged pairs for 60 queries in test set v1

> **The bias.** A new system's unjudged pages score as wrong. Judge its top results too before you compare.

#### [day1#three-metrics] Three numbers catch three different failures

*Ranking metrics*

- **Recall at 10.** Share of relevant pages in the top 10. The model cannot read what is missing.
- **Reciprocal rank (RR).** Does the answer come first? 1 over the rank of the first relevant page; averaged over queries, the mean reciprocal rank (MRR).
- **nDCG at 10.** Normalised discounted cumulative gain: higher grades at higher ranks count more, scaled 0 to 1.

```python
# file: Lab 1.1 · the gain of one ranking
dcg = sum((2**grade[p] - 1) / log2(rank + 1) for rank, p in enumerate(top10, 1))
ndcg = dcg / ideal_dcg   # the same sum over the best possible order
```

#### [day1#baseline-by-language] The average is 0.473: whom does it hide?

*The supplied baseline, sliced*

| Keyword search, top 20 | recall@10 | RR | nDCG@10 |
| --- | --- | --- | --- |
| All 60 | 0.386 | 0.636 | 0.473 |
| Arabic queries | 0.340 | 0.550 | 0.415 |
| English queries | 0.432 | 0.722 | 0.532 |
| Dialect queries | 0.050 | 0.100 | 0.065 |

| Item | Value |
| --- | --- |
| course | 0.674 |
| regulation | 0.574 |
| table | 0.483 |
| service | 0.451 |
| dialect | 0.065 |

nDCG@10 by query type on the right. Test set v1: 60 queries, 30 English and 30 Arabic, 10 of them in Gulf dialect.

#### [day1#report-by-slice] Report every metric by language and by query type

*The report*

- **Version the test set**: v1 is frozen; new queries make v1.1
- **One file per run**: ranking, test-set version, date, settings
- **Slices before averages**: one language or query type at a time; an overall gain can hide a loss on Arabic
- **Small sets are noisy**: 0.01 on 60 queries is not a finding

> **For a Saudi university.** An Arabic assistant measured only in English has not been measured.

#### [day1#check-graded-judgements] Which change to the evaluation would you make first?

*Checkpoint*

**Question:** The assistant's search scores nDCG@10 0.47. A new embedding model scores 0.49 on the same 60 queries, judged only on pages the old system found. What do you do first?

- A. Adopt it: 0.49 is higher than 0.47
- B. Add the new model's top results to the pool, judge them, then compare by language
- C. Judge the model's answers instead of its rankings
- D. Double the test set to 120 queries and rerun

#### [day1#lab-1-1] Graded judgements and a baseline score

Lab 1.1 · 25 min

Judge graded relevance for 40 bilingual queries in pairs, measure agreement with the reference judgements of test set v1, and score the supplied baseline by language and query type.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-304/blob/main/labs/D1_1_judge_graded_relevance.ipynb)

- [ ] The guideline and the pools (3 min)
- [ ] Judge your 20 queries, in pairs (9 min)
- [ ] Agreement with the reference judgements (4 min)
- [ ] Recall at 10, reciprocal rank, nDCG at 10 (6 min)
- [ ] By language and by query type (3 min)
- [ ] ✱ Stretch: Five queries of your own as test set v1.1

### Session 2: Lexical search and Arabic text

#### [day1#s2] Lexical search and Arabic text

*Session 2*

- Explain how BM25 weighs rare and repeated words
- Normalise Arabic text and apply light stemming on both sides
- Measure the gain on Arabic and dialect queries

Course map: Day 1 of 4, session 2 of 4

#### [day1#inverted-index] How does search find a word without reading every page?

*Searching by words*

| Term | Pages |
| --- | --- |
| `withdraw` | Article 25, Circular 2026-031 |
| `postpone` | Article 26 |
| `semester` | 924 of the 2,617 Public pages |

- An inverted index maps each word to its pages; a query looks up only its words
- This is lexical search: exact words only, so "withdrawal" misses "withdraw"
- Every database has one: SQLite FTS5, PostgreSQL full-text search, OpenSearch

#### [day1#bm25-intuition] BM25 (Best Matching 25) ranks pages by the query's words, weighed three ways

*Weighing words*

- **Rarity.** "postpone" in 1 page weighs far more than "semester" in 924.
- **Saturation.** The tenth "postpone" in a page adds little over the third.
- **Length.** A match in a short page counts more than in a long one.

```sql
-- file: Lab 1.2 · SQLite FTS5
CREATE VIRTUAL TABLE idx USING fts5(id UNINDEXED, text);
SELECT id, bm25(idx) FROM idx
 WHERE idx MATCH '"withdraw" OR "course" OR "deadline"'
 ORDER BY bm25(idx) LIMIT 10;   -- lower is better in FTS5
```

#### [day1#arabic-spelling-variants] One Arabic word has several spellings, and BM25 sees each as a stranger

*What Arabic does to word matching*

| Variation | Written | Also written |
| --- | --- | --- |
| Hamza on alif | الأولى | الاولى |
| Final ya and alif maqsura | المستوى | المستوي |
| Ta marbuta and ha | الجامعة | الجامعه |
| Diacritics and tatweel | الدِّراسة | الدراسة |
| Attached "and" | والطلاب | الطلاب |

> **What goes wrong.** Students type fast and skip the hamza; the regulation is typeset carefully.

#### [day1#normalise-both-sides] Clean the words of both the pages and the query

*The fix*

1. **1 · Normalise** remove diacritics and tatweel; unify alif, ya, ta marbuta
2. **2 · Light stem** strip ال, و, ب and common suffixes
3. **3 · Index** these analysed words, not the raw text

- **The classic bug.** Normalising only one side: many matches fail, with no error.
- **Light, not deep.** Root stemming merges different meanings; light stemming only trims the ends.

#### [day1#normalisation-gain] How much does cleaning the words bring back?

*Recall at 10, before and after*

| Item | Value |
| --- | --- |
| Arabic, raw | 0.340 |
| Arabic, normalised | 0.435 |
| English, raw | 0.432 |
| English, normalised | 0.432 |
| Dialect, raw | 0.05 |
| Dialect, normalised | 0.25 |

Test set v1. nDCG@10 overall: 0.473 raw, 0.538 normalised.

#### [day1#dialect-failures] A dialect question after the cleaning: what comes back?

*One question, read by hand*

**Student:** ابي اوقف دراستي ترم كم مره يسمحون

**Top result (weak example):** Article 36, lateness to an exam

> **Vocabulary, not spelling.** اوقف دراستي means "postpone my study"; the regulation says تأجيل الدراسة. No spelling rule bridges that. Arabizi, Arabic typed in Latin letters, shares no script with the pages at all.

#### [day1#vocabulary-gap] Which words of this question does the index hold?

*The index's vocabulary*

A student asks: ماده ما كملتها وش يكتبون بالسجل ("a course I did not finish, what goes on my record?")

| Query word, analysed | Public pages that hold it |
| --- | --- |
| ماد | 119 |
| سجل | 43 |
| ما | 7 |
| كملت | 0 |
| يكتب | 0 |
| وش | 0 |

- **What BM25 returns.** Circular 2024-090 first; Article 43, on the incomplete grade, not in the top 10.
- **How to read it.** The words that carry the question count 0. A word the index never saw matches nothing, however it is spelled.

#### [day1#rewrite-from-corpus] Query rewriting adds the corpus's own words to the question

*Bridging the gap*

| Words added to the query | Pages per added word | Article 43 |
| --- | --- | --- |
| ناقص | 0 | not in top 10 |
| معلق | 0 | not in top 10 |
| تقدير غير مكتمل | 16 · 10 · 1 | first |

- **Take the words from the corpus**: a title or heading
- **Check it**: every added word must be in the index
- **Add, do not replace**: keep the student's words
- **Measure it** on dialect and on the rest

> **What goes wrong.** A rewrite in words the index lacks fails silently.

#### [day1#check-normalisation] Why did Arabic recall fall?

*Checkpoint*

**Question:** The retrieval engineer adds the normaliser and the light stemmer to the indexing pipeline and rebuilds the index. Arabic recall at 10 falls from 0.34 to 0.31. What is the most likely cause?

- A. BM25 cannot rank Arabic text
- B. The Arabic queries are all in dialect
- C. Normalisation needs a deep root stemmer to work
- D. The queries are not passed through the same normaliser

#### [day1#lab-1-2] BM25 with and without Arabic normalisation

Lab 1.2 · 25 min

Run BM25 in SQLite full-text search on raw text and after your own Arabic normalisation and light stemming, and compare recall on Arabic and dialect queries.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-304/blob/main/labs/D1_2_run_bm25_without.ipynb)

- [ ] FTS5 on raw text: the baseline again (4 min)
- [ ] Write the normaliser (7 min)
- [ ] Light stemming and a second index (6 min)
- [ ] Compare by language and on dialect queries (5 min)
- [ ] Read three dialect failures (3 min)
- [ ] ✱ Stretch: Give the title its own column and weight

### Session 3: Dense retrieval and embedding choice

#### [day1#s3] Dense retrieval and embedding choice

*Session 3*

- Embed pages and queries with an open multilingual model
- Follow a model card's input conventions and show why they matter
- Compare exact and approximate indexes on quality, size and latency

Course map: Day 1 of 4, session 3 of 4

#### [day1#embeddings-as-meaning] An embedding places texts with similar meaning close together

*Searching by meaning*

- A model turns each page into **384 numbers**; the query too
- Comparing the query's list with every page's is dense retrieval, or vector search
- **Multilingual** models put Arabic questions near English answers
- No word must match: "drop a course" finds "withdrawal"

- **Two models to compare.** **multilingual-e5-small** and **paraphrase-multilingual-MiniLM-L12-v2**: open models, 384 numbers, laptop-sized.

#### [day1#model-card-prefixes] e5 expects "query:" and "passage:" in front of its inputs

*Read the model card*

```python
# file: Lab 1.3 · step 2
model.encode("query: " + question)
model.encode("passage: " + page_text)
```

| nDCG@10, dense e5 | with prefixes | without |
| --- | --- | --- |
| Arabic | 0.375 | 0.354 |
| English | 0.639 | 0.615 |
| All | 0.507 | 0.484 |

> **What goes wrong.** Nothing fails loudly. Skip one line of the model card and you lose a few points everywhere, without an error message.

#### [day1#two-models-compared] Which search would you ship for the assistant?

*Two models, one test set*

| Dense search, test set v1 | nDCG@10 ar | nDCG@10 en | recall@10 | dialect recall |
| --- | --- | --- | --- | --- |
| multilingual-e5-small | 0.375 | 0.639 | 0.401 | 0.07 |
| multilingual MiniLM | 0.419 | 0.582 | 0.579 | 0.325 |
| BM25 normalised | 0.543 | 0.532 | 0.433 | 0.25 |
| pieces of 2 to 4 letters, no model | 0.558 | 0.513 | 0.395 | 0.26 |

- **Unflattering and true.** Neither model wins every row, and on Arabic both lose to searches with no model.
- **Where dense helps.** e5 on English; MiniLM on dialect, which BM25 could not fix.

#### [day1#embedding-cost] Two embedding costs: the pages and the query

*What embedding costs*

- **7.3 min** to embed all 2,977 pages with e5: once, offline
- **82 ms** to embed one query with e5, online, every time. This is the 95th percentile (p95): 95 of 100 queries are faster
- **252 ms** to embed one query with MiniLM, p95

Measured on a shared laptop; your numbers will differ.

#### [day1#one-model-per-index] Half-way through a change of embedding model, what does search return?

*Changing the embedding model*

| MiniLM index, pages moved to e5 | nDCG@10 | top 10 from moved pages |
| --- | --- | --- |
| 25% | 0.138 | 100% |
| 50% | 0.288 | 100% |
| 75% | 0.399 | 100% |
| 100% | 0.507 | 100% |

- **0.70 to 0.89** cosine similarity (closeness, at most 1) of an e5 query with e5 pages
- **−0.15 to 0.09** the same query with MiniLM pages

> **What goes wrong.** An embedding version mismatch. Both models give 384 numbers, so no error is raised; pages not yet moved never compete.

#### [day1#migrate-by-reembedding] Changing the model without losing a page from search

*The procedure*

1. **1 · Build beside** a new model means a new index: re-embed every page
2. **2 · Measure** the test set by language
3. **3 · Switch together** query model and index at once; keep the old to roll back

- **Record the model.** Store its name with the index; refuse any other.
- **Plan the time.** 7.3 minutes here, far longer at a million pages.

#### [day1#exact-or-approximate] Exact search compares with every page; HNSW walks a graph of neighbours

*Searching the vectors*

1. **Exact (flat)** every page, every query: perfect recall, linear time
2. **Approximate (HNSW)** hierarchical navigable small world: a layered graph, coarse to fine, a few hundred comparisons

| 2,617 Public pages | e5 | MiniLM |
| --- | --- | --- |
| Overlap with exact top 10 | 0.922 | 0.995 |
| HNSW index size | 4.73 MB | 4.73 MB |
| Flat index size | 4.02 MB | 4.02 MB |
| HNSW p95 | 0.53 ms | 0.52 ms |
| Exact p95 | 1.15 ms | 1.29 ms |

#### [day1#check-embedding-choice] Which conclusion does the evidence support?

*Checkpoint*

**Question:** On test set v1, normalised BM25 scores nDCG@10 0.543 on Arabic and dense e5 scores 0.375. On English, e5 scores 0.639 and BM25 0.532. What should the retrieval engineer conclude?

- A. Each method wins on one language, so a combination is worth measuring
- B. Dense retrieval does not work for Arabic and should be dropped
- C. A larger embedding model will beat BM25 on both languages
- D. The two are equal, since their averages are close

#### [day1#lab-1-3] Two embedding models: quality, size and latency

Lab 1.3 · 25 min

Embed a 300-page sample with two open multilingual models, load the supplied full indexes and compare quality, index size and latency, exact and with HNSW.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-304/blob/main/labs/D1_3_embed_300_page.ipynb)

- [ ] Embed the 300-page sample (6 min)
- [ ] What e5's prefixes are for (4 min)
- [ ] Load the full indexes and search exactly (6 min)
- [ ] An HNSW index: recall against exact, size, latency (6 min)
- [ ] One row per model in the results table (3 min)
- [ ] ✱ Stretch: Store the vectors in eight bits

### Session 4: Hybrid search and reranking

#### [day1#s4] Hybrid search and reranking

*Session 4*

- Fuse two rankings with reciprocal rank fusion
- Rerank candidates with a cross-encoder
- Decide on a reranker from its gain and its 95th-percentile latency

Course map: Day 1 of 4, session 4 of 4

#### [day1#errors-differ] Which questions does each search find?

*Two searches, two blind spots*

- **BM25 finds.** Course codes, circular numbers, article numbers, exact names: "CSC 301", "2025-118".
- **Dense finds.** Paraphrases, everyday words, the other language: "drop a course".

> **They fail on different queries, so run both and merge: hybrid search.** An identifier has no meaning to embed; "14 days" sits close to "41 days".

#### [day1#score-scales] Can you add a BM25 score to a cosine score?

*Merging two rankings*

| Item | Value |
| --- | --- |
| BM25 range | 0.3 to 28.4 |
| Cosine range | 0.78 to 0.93 |

| Rescaled scores, dense weight alpha | nDCG@10 |
| --- | --- |
| alpha 0.3 | 0.570 |
| alpha 0.5 | 0.569 |
| alpha 0.7 | 0.556 |

> **What goes wrong.** Add raw scores and BM25 decides everything. Rescale them and you must tune a weight, which moves with every corpus change.

#### [day1#reciprocal-rank-fusion] Reciprocal rank fusion (RRF) adds 1 / (60 + rank) from each list

*Use ranks, not scores*

```python
# file: Lab 1.4 · step 1
def rrf(rankings, k=60):
    score = defaultdict(float)
    for ranking in rankings:
        for rank, page in enumerate(ranking, 1):
            score[page] += 1 / (k + rank)
    return sorted(score, key=score.get, reverse=True)
```

| Test set v1 | recall@10 | MRR | nDCG@10 |
| --- | --- | --- | --- |
| BM25 normalised | 0.433 | 0.729 | 0.538 |
| dense e5 | 0.401 | 0.691 | 0.507 |
| RRF of the two | 0.455 | 0.776 | 0.570 |

#### [day1#cross-encoder-reranker] A cross-encoder reads the query and each candidate together

*The second stage*

1. **1 · First stage** fused top 30, in milliseconds
2. **2 · Rerank** reorder them: one model call per (query, page) pair
3. **3 · Top 5** what the generator reads

- **Why it is better.** It judges whether this page answers this question.
- **Why it is slow.** One pass per candidate per query; nothing is computed ahead.

#### [day1#day1-results-table] What does each stage gain, and what does it cost?

*The Day 1 results*

| Method | nDCG@10 ar | nDCG@10 en | recall@10 | MRR | p95 ms |
| --- | --- | --- | --- | --- | --- |
| BM25 normalised | 0.543 | 0.532 | 0.433 | 0.729 | 6.9 |
| dense e5 | 0.375 | 0.639 | 0.401 | 0.691 | 84.1 |
| hybrid RRF | 0.510 | 0.630 | 0.455 | 0.776 | 91.1 |
| hybrid RRF + rerank 30 | 0.566 | 0.700 | 0.499 | 0.872 | 10,971 |

Reranking gains the most and costs a hundred times the latency, on a laptop without a GPU.

#### [day1#rerank-depth] How deep should the reranker go?

*Rerank depth*

| Item | Value |
| --- | --- |
| depth 5 · 1.9 s | 0.608 |
| depth 10 · 3.7 s | 0.617 |
| depth 20 · 7.3 s | 0.633 |
| depth 30 · 11.0 s | 0.633 |

nDCG@10 by depth, with p95 latency on the laptop. No reranker: 0.570.

> **Takeaway.** Most of the gain comes from the top 10. Set the latency budget, then the deepest rerank that fits.

#### [day1#check-reranker-decision] Should the assistant ship the reranker?

*Checkpoint*

**Question:** Retrieval must answer within 400 ms at p95. Reranking the top 30 raises nDCG@10 from 0.570 to 0.633 and takes 11 s at p95 on the current servers, which have no GPU. What do you recommend?

- A. Ship it: quality matters more than speed
- B. Ship it with a rerank depth of 5
- C. Ship hybrid RRF now and measure the reranker on a GPU before deciding
- D. Ship BM25 alone, since reranking is too slow

#### [day1#lab-1-4] Fusion, a reranker and its latency

Lab 1.4 · 25 min

Fuse lexical and dense rankings, add a reranker on the fused top 30 and report the gain by language against the added latency in the Day 1 results table.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-304/blob/main/labs/D1_4_fuse_lexical_dense.ipynb)

- [ ] Reciprocal rank fusion (7 min)
- [ ] Score fusion and the problem of scales (5 min)
- [ ] Rerank the fused top 30 (6 min)
- [ ] The gain against the added latency (7 min)
- [ ] ✱ Stretch: The rerank depth that fits a latency budget

#### [day1#wrap-up] Three things to keep

*Day 1 · wrap-up*

- **Measure retrieval alone.** A versioned test set with graded judgements, reported by language and query type.
- **Arabic needs analysis.** Normalise both sides: Arabic recall 0.34 to 0.44. Dialect needs other words.
- **Gain and latency in one row.** Fusion is nearly free; reranking gains most and may not fit the budget.

#### [day1#next] Day 2: Prepare the corpus

*Next*

Tomorrow: scanned pages that come out empty, tables cut in half, amended rules, and pages a student must never see.
