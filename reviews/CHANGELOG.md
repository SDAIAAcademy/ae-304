# Changes

## 2027.8.0 (2026-12-29)

Course outcomes, hours, slide ids, checkpoints, questions and existing data are unchanged.

- Added (Lab 2.1, step 6, "Answers that are pictures", 7 minutes): three routes to an answer in a chart, on 12 invented leaflets. The results in `labs/data/charts/` were recorded once with one small vision model and one small page-embedding model on one T4 GPU; the lab reads them, and nothing is downloaded. One more checkpoint question.
- Changed (Lab 2.1): still 25 minutes. The other steps are shorter, because the edit distance, the table reader and the two routing patterns are now supplied. Their results are the same.
- Changed (day 2, session 1): `three-routes-to-a-chart` now gives the measured figures, beside chance and with Arabic apart.
- Added: two model cards in the sources.

## 2027.7.0 (2026-12-27)

Course outcomes, hours, slide ids, checkpoints and existing questions are unchanged.

- Added (day 3, session 4): compiled pages, in four slides: `compiled-page`, `claim-with-source`, `claims-go-stale`, `compiled-or-search`. The session is now "Graphs and compiled pages".
- Changed: Lab 3.4 is "A course graph and a compiled page", still 25 minutes. The graph part is shorter: participants write the prerequisite edges and one tool, and the rest is supplied. They then write `check_claims` and compare the page with search and with sending every source. The page and its planted faults were written by the author (`labs/data/compiled/`). The graph's results are the same. After review: clearer Arabic in three of the eight questions, and the lab says that its pay-back figure counts read and written tokens alike; no result changed.
- Added (day 2, session 1): `chart-without-text` and `three-routes-to-a-chart`, on answers that are pictures. They give no figures, because the course has not measured the routes.
- Added: practice questions `re-lo3-chart-route`, `re-lo4-compiled-access`, `re-lo5-compiled-stale`, `re-lo5-compiled-or-search`; the term "compiled page"; seven sources.
- Shortened, to make room: four slides of day 2 and ten of day 3. No slide was removed.

## 2027.6.1 (2026-12-24)

No outcome, slide id, lab, data or question changed.

- Capstone notes: the deadline of the follow-up task is the one on the slide. The notes no longer ask you to confirm it.

## 2027.6.0 (2026-12-22)

No lab, data, checkpoint or answer key changed.

- Added: the README and the rubric slide of the capstone deck state the marks (repository 75%, live defence 25%) and the pass rule (70% overall, with at least 60% on the capstone rubric).
- Added: a tracked follow-up task, in the README and on the closing slide: make the improvement named in the defence, run the test set before and after it, and send the trainer the link within four weeks of the capstone day. The format line names the task again.
- Added (notes of `chunking-results`, Day 2): what happens with windows of 300 words, which the lab does not try, and why the recommendation stands.

## 2027.5.0 (2026-12-20)

The public text promises only what the course has. No lab, data, checkpoint or answer key changed.

- Changed: "guided pre-work" had no material behind it. The README now has a short section "Before Day 1" with the topics to revise and the practice questions as a self-check, and the format line says so.
- Removed: the "tracked follow-up task" in the format line, which the course describes nowhere.

## 2027.4.1 (2026-12-20)

- Corrected (day 1): `graded-relevance` and the notes of `lab-1-1` use the grading guideline of Lab 1.1. `inverted-index` and `bm25-intuition` give the corpus's real pages and counts. Normalising one side makes many matches fail, not all: Arabic recall falls from 0.34 to 0.31 (`normalise-both-sides`, `check-normalisation`, Lab 1.2). The notes on PyArabic and LanceDB follow their documentation.
- Corrected (day 2): the naive tagger reads a missing label as Public, it does not read page text (`label-from-document`, `check-permissions`). The utility check uses the 60 queries of test set v1 (`leak-and-utility`). Shared words between windows did not help (`fixed-windows-cut-tables`). Lab 2.3 states the measured overlap of the copies.
- Corrected (day 3): a file listing is complete, not cheap (`three-tools`, `choice-has-a-cost`, Lab 3.1, `re-lo5-count-tool`). Dialect is no longer named as a strength of `vector_search`, because e5 scored below keywords on it; `check-tool-choice` now asks a paraphrase question of Lab 3.1. `check-graph` uses a real chain (PHY 112). Lab 3.4 says why search breaks on chains.
- Corrected (day 4): `free-sql-results`, `what-sql-reads`, the notes of `tokens-per-question` and `context-recall-first`, and the text of Labs 4.1 to 4.4, now match the lab output. The RAGAS source line names the scores the paper defines.
- Corrected: `labs/README.md` gives 96 articles, and 33 circular pages that amend one.
- Reworded: two weak options of `check-chunking` and one of `re-lo3-tables-cut`, so that only the key is right. `review-day1` is shorter, so that it fits once answered. All keys are unchanged.

## 2027.4.0 (2026-12-19)

- Pacing: content now appears step by step, and the notes say what each press shows and what to ask before it. Headings that gave an answer away are now questions or neutral, and the finding comes last.
- Terms: 65 terms are defined where the room first meets them and listed in `course.json` under `terms`. Wording that used a term before its slide is changed.
- Added (day 1): `course-map`, and `course-assumes`, three lines on what the course assumes. Day 3 and the end of day 2 recall an agent, a token and indirect prompt injection in one line each.
- Kickers name the idea instead of the lab step; the lab reference is in the notes. Notes no longer rely on another course.
- Corrected: `near-duplicates` (day 2) said word shingles are runs of 3 words; Lab 2.3 uses runs of 5, and the overlap on the slide was measured with 5.
- Removed: the next-course line on the capstone's `what-next`.
- Practice: `re-lo1-pool-bias`, `re-lo2-normalise-query` and `re-lo2-exact-or-approximate` no longer use a term from a later session; keys are unchanged.
- Review fixes: questions in the notes that a heading, label or kicker already answered are reworded, or the slide text is now neutral (all four days). `normalisation-gain` shows raw English beside normalised English. HNSW and MRR are spelled out on their slides. `iterative-trace` is now about how to word each search.
- Review fixes: `check-permissions` and `check-context-order` say one option each in plain words; keys are unchanged. The note of `assemble-code` gives the right near-duplicate measure. The README states LO5 as `course.json` does.

## 2027.3.1 (2026-12-15)

- Practice: `re-lo2-exact-or-approximate` (day 1, session 3, slide `exact-or-approximate`), an exam-style question on exact against approximate nearest-neighbour search: recall against latency, and when exact search is fine. The practice pool now has 47 questions.

## 2027.3.0 (2026-12-14)

- Replaced: day 3, session 3 "Paging and offloading" (offloading large tool results is context engineering for agents, taught in AE-302) by "Assembling the context": which passages the model reads, how many and in which order, strongest first, weak and duplicate passages left out, a token budget, and position effects in a long context. New slides `context-is-assembled`, `window-is-not-reading`, `answering-page-moved`, `standin-reader`, `strongest-first`, `weak-passages-cost`, `assemble-code`, `four-designs`, `floor-by-slice`, `check-context-order`; removed `large-results`, `truncation-fails`, `offload-to-file`, `offload-results`, `paging-instead`, `check-offload`.
- Replaced: Lab 3.3 `D3_3_offload_large_search` by `D3_3_assemble_context` ("Where the evidence sits in the context"). Without a key it uses `assistant_tools.standin_reader`, a script written after Liu et al., Lost in the Middle (TACL 2024), and says that its numbers describe the script; with a key the same cells ask the hosted model to cite a passage. Removed `list_courses`, `standin_count` and the reference `D3_3_offloaded.json`; `data/agent/large_questions.jsonl` stays because the supplied query vectors include it.
- Changed: LO5 now covers the context handed to the model and its evidence names a context design measured on correct citations and tokens; the course description says so.
- Added: `context-recall-first` (day 4, session 4): context recall, faithfulness and answer relevance on the attribution ladder; fix the retriever while context recall is low.
- Added (day 1): a character n-gram row in `two-models-compared`, computed by the new `labs/_tools/char_ngram_baseline.py`; start simple and add embeddings where a slice shows a gap, and choosing an embedding model by licence, input length and where it may run (hosting in the Kingdom), in its notes; identifiers, negation and numbers in `errors-differ`; Arabizi in `dialect-failures` and the notes of `rewrite-from-corpus`. Day 1 prose shortened to 2,599 words on slides.
- Reworded: the day 2 review question (now on keeping a query rewrite), the day 4 review question (now on assembling a context), the notes of `tool-loop` and the summary card of the day 3 `wrap-up`.
- Practice: 20 exam-style questions, one or more per session (`re-lo1-recall-rr` to `re-lo3-fix-at-component`), two of them "choose TWO"; `re-lo5-offload` replaced by `re-lo5-context-budget`.
- Sources: Liu et al. (Lost in the Middle) and Es et al. (RAGAS).
- Case names: the university and its assistant are described instead of named (a public university with six colleges, the case organisation; the regulations assistant); the first slide of day 1 is now `university-assistant`. The helper modules are renamed `labs/university.py` (`import university as U`), `labs/university_content.py` and `labs/assistant_tools.py` (`import assistant_tools as T`). The model instructions of Labs 3.1, 3.3, 3.4 and 4.3 name the role instead and keep the same token estimate, so no figure moves.
- Review fixes (practice bank): in 19 older single-answer items the key was the longest option. Eleven have rewritten options so that length gives nothing away, and eight are among the re-aimed items below (the two true/false items are left as they are). Nine older items asked what a newer item asks and are re-aimed to another point of the same session, keeping id, outcome, level and key position: `re-lo2-model-change` (the migration plan), `re-lo3-route` (text and table scores), `re-lo3-heading-path` (why answerability, not recall), `re-lo3-attribute` (failures move down the ladder), `re-lo4-prefilter` (labels inherited from the document), `re-lo4-validity` (staleness tests in both languages), `re-lo5-tool-choice` (keyword search for a circular number), `re-lo5-graph` (why search answers plan questions) and `re-lo6-decision` (keeping the validator).
- Review fixes (labs): Lab 1.4's weighted fusion and Lab 4.2's grouped metrics break ties by page id and by the group columns, so a run gives the same order every time (before, the order of tied pages followed Python's hash seed); alpha 0.5 now scores nDCG@10 0.569 (the slide said 0.566).

## 2027.2.0 (2026-11-24)

- Added: query rewriting into the corpus's own words, on `vocabulary-gap` and `rewrite-from-corpus` (day 1, session 2), with an optional rewrite cell in Lab 1.2 step 5 and the practice question `re-lo2-rewrite-vocabulary`.
- Added: one embedding model per index, and re-embedding the whole corpus when the model changes, on `one-model-per-index` and `migrate-by-reembedding` (day 1, session 3), with an optional cell in Lab 1.3 step 3 and the practice question `re-lo2-model-change`.
- Added: the script `labs/_tools/rewrite_and_migration.py`, which computes the figures of the four new slides.
- Removed: `quantised-vectors` (day 1); the eight-bit stretch is introduced in the notes of `exact-or-approximate` and its result is in the notes of `lab-1-3`.
- Reworded: `dialect-failures` (one example, a new takeaway), the dialect card of `wrap-up` (day 1), Lab 1.2 checkpoint question 3; Lab 1.3 has a fourth checkpoint question.
- Notes: `one-circular-changes` (day 4) says incremental re-embedding holds only within one model.
