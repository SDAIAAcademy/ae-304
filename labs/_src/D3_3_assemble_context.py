# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "openai>=1.60", "python-dotenv>=1.0"]
# ///
# %% [markdown]
# # Lab 3.3 · Where the evidence sits in the context
#
# Day 3 · Session 3 (Assembling the context) · 25 min.
#
# Search returns a ranking; the model reads a context. Which passages go in, how many, and in which order
# is a design decision with its own measurements. You move the answering page through a context of 20
# passages and measure how often the reader still answers from it. Then you assemble contexts strongest
# first, with weak and duplicate passages left out and a token budget, and compare four designs on correct
# citations and tokens.
#
# **The reader.** A free hosted model when a key works: it must cite the one passage that answers. Without a
# key, the scripted stand-in `assistant_tools.standin_reader`. It is a script written after a published finding
# (models use the start and the end of a long context better than the middle: Liu et al., "Lost in the
# Middle", TACL 2024). Its numbers show the method; they do not show how any model behaves.
#
# **Reference state.** Test set v1 (20 of its 60 queries, chosen with seed 304), Day 1's first stages (BM25
# normalised and dense e5, fused with RRF) and the supplied cross-encoder scores of the fused top 30.
#
# **Tasks**
# - [ ] 1 · The context you send (4')
# - [ ] 2 · Move the answering page (6')
# - [ ] 3 · Assemble: strongest first, weak and duplicates out, a budget (7')
# - [ ] 4 · Four contexts, one table (5')
# - [ ] 5 · A rule for the assistant (3')
# - [ ] ✱ Stretch · Tokens against correct citations, budget by budget

# %%
import os, sys, subprocess
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    REPO_URL = "https://github.com/SDAIAAcademy/ae-304.git"
    if not Path("/content/ae-304").exists():
        subprocess.run(["git", "clone", "-q", REPO_URL, "/content/ae-304"], check=True)
    os.chdir("/content/ae-304/labs")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-colab.txt"], check=True)
else:
    while not Path("university.py").exists() and Path.cwd() != Path.cwd().parent:
        os.chdir("..")  # solutions/ notebooks run from labs/
sys.path.insert(0, os.getcwd())

import json
import random
import re

import numpy as np
import pandas as pd

import university as U
import assistant_tools as T

PAGES = U.pages()
PUBLIC = np.array([U.labels()[p["page_id"]][0] == "Public" for p in PAGES])
QUERIES, QRELS = U.testset("v1")
CE = U.rerank_scores()
LEX = U.fts_index(U.public_pages())
QS = sorted(random.Random(304).sample(QUERIES, 20), key=lambda q: q["query_id"])[: U.pick(20, 8)]
OUT = U.lab_dir("D3_3")


def fused(q: dict) -> list[str]:
    """Day 1's first stage: BM25 normalised and dense e5, top 100 each, fused with RRF (Public pages only)."""
    lex = [i for i, _ in U.fts_query(LEX, q["text"], 100)]
    qv = U.embed_query(q["text"], "e5")
    dense = [i for i, _ in U.dense_query(qv, "e5", 100, PUBLIC)] if qv is not None else []
    return U.rrf([lex, dense])


def slice_of(q: dict) -> str:
    return "dialect" if q["type"] == "dialect" else q["lang"]


RANKED = {q["query_id"]: fused(q) for q in QS}
GOLD = {q["query_id"]: sorted(p for p, g in QRELS[q["query_id"]].items() if g == 3) for q in QS}
SYSTEM = ("You answer students of a public university from the numbered passages only. Reply with the id of the one "
          "passage that answers the question, in square brackets, such as [P0123], then one sentence. If no passage "
          "answers it, reply [NONE].")


def read(question: str, pids: list[str]) -> str | None:
    """The page id the reader answers from, or None: the hosted model when a key works, otherwise the stand-in."""
    if U.model_mode() == "live":
        context = "\n\n".join(f"[{p}] {T.passage_text(p)}" for p in pids)
        try:
            r = U.chat([{"role": "system", "content": SYSTEM},
                        {"role": "user", "content": f"PASSAGES\n\n{context}\n\nQUESTION\n{question}"}], temperature=0)
            m = re.search(r"\[(P\d{4})\]", r["content"] or "")
            return m.group(1) if m and m.group(1) in pids else None
        except U.ModelUnavailable:
            pass
    return T.standin_reader(question, pids)


def tokens(pids: list[str]) -> int:
    return sum(U.count_tokens(T.passage_text(p)) for p in pids)


print(len(QS), "questions:", pd.Series([slice_of(q) for q in QS]).value_counts().to_dict())

# %% [markdown]
# ## 1 · The context you send (4')
#
# For each question: where the answering page (grade 3) sits in the search order and in the reranker's
# order, and what the top 5, 10 and 20 passages cost in estimated tokens.

# %%
rows = []
for q in QS:
    qid, ranked, ce = q["query_id"], RANKED[q["query_id"]], CE.get(q["query_id"], {})
    by_ce = sorted((p for p in ranked[:30] if p in ce), key=lambda p: -ce[p])
    rows.append({"qid": qid, "slice": slice_of(q),
                 "search rank": next((i for i, p in enumerate(ranked, 1) if p in GOLD[qid]), None),
                 "reranker rank": next((i for i, p in enumerate(by_ce, 1) if p in GOLD[qid]), None),
                 "tokens top 5": tokens(ranked[:5]), "top 10": tokens(ranked[:10]), "top 20": tokens(ranked[:20])})
SENT = pd.DataFrame(rows)
print(SENT.to_string(index=False))
print("\nmean tokens:", SENT[["tokens top 5", "top 10", "top 20"]].mean().round(0).to_dict())

# %% [markdown]
# 🔍 The answering page is usually near the top already. The question for the rest of the lab: what does the
# reader do with everything around it?
#
# ## 2 · Move the answering page (6')
#
# Keep 19 passages that do not answer the question (grade 0 or 1, in search order) and put the answering page
# at position 1, 5, 10, 15 or 20.
#
# ✏️ **Exercise** · `place(distractors, gold, position)`: the context with `gold` at `position` (counted from 1)
# and the distractors around it in their order.

# %%
def place(distractors: list[str], gold: str, position: int) -> list[str]:
    # BEGIN SOLUTION
    return distractors[: position - 1] + [gold] + distractors[position - 1:]
    # END SOLUTION


POSITIONS = (1, 5, 10, 15, 20)


def sweep(place_fn) -> pd.DataFrame:
    rows = []
    for q in QS:
        qid, grades = q["query_id"], QRELS[q["query_id"]]
        gold = GOLD[qid][0]
        distractors = [p for p in RANKED[qid] if grades.get(p, 0) <= 1][:19]
        for pos in POSITIONS:
            context = place_fn(distractors, gold, pos)
            rows.append({"qid": qid, "position": pos, "correct": read(q["text"], context) == gold})
    return pd.DataFrame(rows)


try:
    SWEEP = sweep(place)
except NotImplementedError:
    SWEEP = sweep(lambda d, g, pos: d[: pos - 1] + [g] + d[pos - 1:])
CURVE = SWEEP.groupby("position")["correct"].mean().round(2)
print(CURVE.to_string())
U.check(CURVE.loc[1] > CURVE.loc[10], "the answering page is used more often at the start than in the middle")

# %% [markdown]
# 🔍 Same page, same question, same 19 neighbours: only the position changed. Which positions would you trust?
#
# ## 3 · Assemble: strongest first, weak and duplicates out, a budget (7')
#
# ✏️ **Exercise** · `assemble(ranked, scores, floor, budget)`: take the top 30 of the search; keep the
# passages whose reranker score is at least `floor`; order them strongest first; skip a passage that is a
# near-duplicate of one already kept (`T.near_duplicate(text_a, text_b)`); stop before the context passes
# `budget` estimated tokens (`U.count_tokens(T.passage_text(pid))`).

# %%
def assemble(ranked: list[str], scores: dict, floor: float = -3.0, budget: int = 900) -> list[str]:
    # BEGIN SOLUTION
    candidates = sorted((p for p in ranked[:30] if scores.get(p, float("-inf")) >= floor), key=lambda p: -scores[p])
    kept, used = [], 0
    for p in candidates:
        text = T.passage_text(p)
        if any(T.near_duplicate(text, T.passage_text(k)) for k in kept):
            continue
        n = U.count_tokens(text)
        if used + n > budget:
            break
        kept.append(p)
        used += n
    return kept
    # END SOLUTION


try:
    ASSEMBLED = {q["query_id"]: assemble(RANKED[q["query_id"]], CE.get(q["query_id"], {})) for q in QS}
except NotImplementedError:
    ASSEMBLED = {k: v for k, v in U.reference("D3_3_assembled").items() if k in RANKED}
U.save_reference("D3_3_assembled", ASSEMBLED)
print({k: len(v) for k, v in ASSEMBLED.items()})
U.check(all(tokens(v) <= 900 for v in ASSEMBLED.values()), "every assembled context fits the 900-token budget")

# %% [markdown]
# ## 4 · Four contexts, one table (5')
#
# A sends the top 20 in search order, as many pipelines do. B sends the same 20 passages strongest first.
# C sends the top 5 in search order. D sends your assembled context.

# %%
DESIGNS = {
    "A top 20, search order": lambda qid: RANKED[qid][:20],
    "B top 20, strongest first": lambda qid: sorted(RANKED[qid][:20], key=lambda p: -CE.get(qid, {}).get(p, -99.0)),
    "C top 5, search order": lambda qid: RANKED[qid][:5],
    "D assembled": lambda qid: ASSEMBLED[qid],
}
rows = []
for q in QS:
    qid = q["query_id"]
    for name, make in DESIGNS.items():
        context = make(qid)
        rows.append({"design": name, "qid": qid, "slice": slice_of(q), "correct": read(q["text"], context) in GOLD[qid],
                     "passages": len(context), "tokens": tokens(context)})
FOUR = pd.DataFrame(rows)
SUMMARY = FOUR.groupby("design")[["correct", "passages", "tokens"]].mean().round(2)
print(SUMMARY.to_string())
print("\ncorrect by slice:\n", FOUR.pivot_table(index="slice", columns="design", values="correct").round(2).to_string())
FOUR.to_json(OUT / "context_compare.json", orient="records", force_ascii=False)
U.check(SUMMARY.loc["D assembled", "tokens"] < SUMMARY.loc["A top 20, search order", "tokens"] / 3,
        "the assembled context costs less than a third of the top 20")
U.check(SUMMARY.loc["D assembled", "correct"] >= SUMMARY.loc["A top 20, search order", "correct"],
        "and cites the answering page at least as often")

# %% [markdown]
# 🔍 Read the dialect row. Which design loses there, and is it the reader or the floor?
#
# ## 5 · A rule for the assistant (3')
#
# The floor decides which passages are weak. Try a stricter one, read the slices, and write the rule down
# with the evidence for it.

# %%
try:
    strict = {q["query_id"]: assemble(RANKED[q["query_id"]], CE.get(q["query_id"], {}), floor=0.0) for q in QS}
    lost = [q["query_id"] for q in QS if not set(strict[q["query_id"]]) & set(GOLD[q["query_id"]])
            and set(ASSEMBLED[q["query_id"]]) & set(GOLD[q["query_id"]])]
    print("floor 0.0 drops the answering page of:", lost or "no question")
except NotImplementedError:
    print("(write assemble in step 3 first)")
RULE = {"candidates": "top 30 of BM25 + dense e5 fused with RRF", "floor": -3.0, "order": "reranker score, strongest first",
        "near_duplicates": "dropped (word-pair Jaccard 0.8)", "budget_tokens": 900,
        "measured": SUMMARY.reset_index().to_dict(orient="records"), "reader": U.model_mode(),
        "revisit_when": "the reranker, the embedding model or the reader changes; re-run on test set v1 by slice"}
(OUT / "context_rule.json").write_text(json.dumps(RULE, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in RULE.items() if k != "measured"}, ensure_ascii=False, indent=1))

# %% [markdown]
# ## ✱ Stretch · Tokens against correct citations, budget by budget
#
# Run design D with budgets of 300, 600, 900 and 1,500 tokens and print correct citations against mean
# tokens. Where does a larger budget stop paying?

# %%
try:
    # BEGIN SOLUTION
    for budget in (300, 600, 900, 1500):
        ctx = {q["query_id"]: assemble(RANKED[q["query_id"]], CE.get(q["query_id"], {}), budget=budget) for q in QS}
        ok = np.mean([read(q["text"], ctx[q["query_id"]]) in GOLD[q["query_id"]] for q in QS])
        print(f"budget {budget:>5}: correct {ok:.2f}, mean tokens {np.mean([tokens(v) for v in ctx.values()]):.0f}")
    # END SOLUTION
except NotImplementedError:
    print("(not attempted yet: the reference solution is in solutions/)")

# %% [markdown]
# ## Checkpoint
#
# 1. The answering page is in the context, at position 10 of 20, and the answer cites another page. Which
#    component lost the answer?
#    <details><summary>Answer</summary>Neither retrieval nor ranking: the page was retrieved. The context was assembled
#    badly: too many weak passages, and the strong one in the middle.</details>
# 2. Why order by the reranker's score and not by the search order?
#    <details><summary>Answer</summary>Fusion orders by agreement between two searches; the reranker reads the question and
#    the passage together, so its order is closer to "which passage answers this".</details>
# 3. A model's window holds 128,000 tokens. Why keep the context at 900?
#    <details><summary>Answer</summary>The window is what the model can accept, not what it reads well; every weak passage
#    is a distractor you also pay for on every call.</details>
#
# **Carry forward.** `artifacts/D3_3/context_compare.json` and `context_rule.json`: the context design and its
# evidence (LO5).
