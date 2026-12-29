# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2"]
# ///
# %% [markdown]
# # Lab 2.1 · Two parsers scored on 30 pages
#
# Day 2 · Session 1 (Parsing is a separate problem) · 25 min.
#
# Retrieval can only find text the parser produced. The corpus of the case organisation, a public
# university with six colleges, mixes digital pages (a text layer exists) with scanned Arabic circulars
# (only an image). You score two parsers against reference text on 30 pages: parser A reads the text
# layer, parser B runs character recognition with layout analysis. You measure word error rate and
# table-cell accuracy by page type and write a routing rule. Last, you compare three ways to answer from
# a page whose answer is only in a chart.
#
# **About the parser outputs.** The files in `data/parsing/parser_a/` and `parser_b/` were written by
# `prepare_data.py` to reproduce the typical failures of the two kinds of parser on Arabic pages
# (presentation forms, visual word order, lost table cells, confused letters). The scoring code is the
# same you would run on the output of Docling, Unstructured or Tesseract.
#
# **Tasks**
# - [ ] 1 · One page, three ways (2')
# - [ ] 2 · Word error rate after normalisation (5')
# - [ ] 3 · Table-cell accuracy (5')
# - [ ] 4 · Scores by page type (3')
# - [ ] 5 · A routing rule, and its score (3')
# - [ ] 6 · Answers that are pictures (7')
# - [ ] ✱ Stretch · Repair the text layer and score it again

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
import re
import unicodedata

import pandas as pd

import university as U

BASE = U.DATA / "parsing"
PAGES = U.jsonl("parsing/pages.jsonl")


def load(kind, pid):
    ext = "md" if kind == "reference" else "txt"
    return (BASE / kind / f"{pid}.{ext}").read_text(encoding="utf-8").strip()


DOCS = {p["page"]: {k: load(k, p["page"]) for k in ("reference", "parser_a", "parser_b")} for p in PAGES}
print(pd.DataFrame(PAGES).groupby(["source", "has_table"]).size().rename("pages"))

# %% [markdown]
# ## 1 · One page, three ways (2')

# %%
pid = next(p["page"] for p in PAGES if p["source"] == "digital" and p["lang"] == "ar" and p["has_table"])
for kind in ("reference", "parser_a", "parser_b"):
    print(f"--- {kind}\n" + "\n".join(DOCS[pid][kind].splitlines()[:6]))

# %% [markdown]
# 🔍 Parser A's Arabic looks right on screen, and is not: the letters are presentation forms (U+FExx) and
# the words run in visual order, last word first. A search index sees neither as the same text.

# %% [markdown]
# ## 2 · Word error rate after normalisation (5')
#
# Word error rate is the edit distance between the word sequences (insertions, deletions, substitutions)
# divided by the number of reference words. Normalise both sides first (NFKC, then `U.normalise`) so that
# you score the parse, not the spelling convention.
#
# `edit_distance` is supplied. ✏️ **Exercise** · Write `wer(reference, hypothesis)`: at most 1.0, and an
# empty hypothesis scores 1.0.

# %%
def words(text):
    return re.findall(r"\w+", U.normalise(unicodedata.normalize("NFKC", text)))


def edit_distance(r: list[str], h: list[str]) -> int:
    """The fewest insertions, deletions and substitutions of words that turn h into r."""
    prev = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        cur = [i] + [0] * len(h)
        for j, hw in enumerate(h, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rw != hw))
        prev = cur
    return prev[-1]


def wer(reference: str, hypothesis: str) -> float:
    # BEGIN SOLUTION
    r, h = words(reference), words(hypothesis)
    if not h:
        return 1.0
    return min(1.0, edit_distance(r, h) / max(1, len(r)))
    # END SOLUTION


# %%
# Check, with a safety net
try:
    toy = wer("the final examination", "the examination final")
except NotImplementedError:
    def wer(reference, hypothesis):
        return U.reference_wer(words(reference), words(hypothesis))
    toy = wer("the final examination", "the examination final")
print("toy WER:", round(toy, 3))
U.check(abs(toy - 2 / 3) < 1e-9, "a swapped word pair costs two edits out of three words")

# %% [markdown]
# ## 3 · Table-cell accuracy (5')
#
# A table is only useful if each cell stays in its row and column. Read the reference table as rows of
# cells, and count the reference cells that appear in the same row of the parse at the same position.
#
# `cells(text)` is supplied: the rows of every pipe table, each row a list of normalised cell strings.
# ✏️ **Exercise** · `cell_accuracy(ref, hyp)` is the share of reference cells matched, or `None` when the
# reference has no table.

# %%
def cells(text: str) -> list[list[str]]:
    rows = []
    for line in text.splitlines():
        if line.startswith("|") and not line.startswith("|---"):
            rows.append([" ".join(words(c)) for c in line.strip().strip("|").split("|")])
    return rows


def cell_accuracy(ref: str, hyp: str) -> float | None:
    # BEGIN SOLUTION
    R, H = cells(ref), cells(hyp)
    if not R:
        return None
    hit = total = 0
    for i, row in enumerate(R):
        for j, c in enumerate(row):
            total += 1
            hit += i < len(H) and j < len(H[i]) and H[i][j] == c
    return hit / total
    # END SOLUTION


try:
    print(cell_accuracy(DOCS[pid]["reference"], DOCS[pid]["parser_b"]))
except NotImplementedError:
    def cell_accuracy(ref, hyp):
        return None
    print("(safety net: no table scores)")

# %% [markdown]
# ## 4 · Scores by page type (3')

# %%
rows = []
for p in PAGES:
    d = DOCS[p["page"]]
    for parser in ("parser_a", "parser_b"):
        rows.append({"page": p["page"], "source": p["source"], "table": p["has_table"], "lang": p["lang"], "parser": parser,
                     "WER": wer(d["reference"], d[parser]), "cells": cell_accuracy(d["reference"], d[parser])})
SCORES = pd.DataFrame(rows)
BY_TYPE = SCORES.groupby(["source", "table", "parser"])[["WER", "cells"]].mean().round(3)
print(BY_TYPE)
(U.lab_dir("D2_1") / "parsing_scores.json").write_text(SCORES.to_json(orient="records", force_ascii=False))
U.check(SCORES[(SCORES.source == "scanned") & (SCORES.parser == "parser_a")]["WER"].min() == 1.0, "the text layer of a scanned page is empty")

# %% [markdown]
# 🔍 Which parser wins on English digital pages? On Arabic digital pages? Which number would you never have
# seen if you had scored all 30 pages as one average?

# %% [markdown]
# ## 5 · A routing rule, and its score (3')
#
# ✏️ **Exercise** · `route(text_layer)` returns `"parser_a"` or `"parser_b"` from what the text layer
# looks like, without the reference: an empty layer, presentation forms (U+FB50 to U+FEFF) or a table
# that lost its pipes all send the page to parser B. The two patterns are supplied; use `.search(text_layer)`.

# %%
FORMS = re.compile("[\ufb50-\ufdff\ufe70-\ufefc]")                      # Arabic presentation forms
TWO_CODES = re.compile(r"\b[A-Z]{3} \d{3}\b.*\b[A-Z]{3} \d{3}\b")  # two course codes on a line: a table row


def route(text_layer: str) -> str:
    # BEGIN SOLUTION
    if not text_layer.strip():
        return "parser_b"
    if FORMS.search(text_layer):
        return "parser_b"
    if "|" not in text_layer and TWO_CODES.search(text_layer):
        return "parser_b"
    return "parser_a"
    # END SOLUTION


try:
    chosen = {p["page"]: route(DOCS[p["page"]]["parser_a"]) for p in PAGES}
except NotImplementedError:
    chosen = {p["page"]: "parser_b" for p in PAGES}
routed = SCORES[[chosen[r.page] == r.parser for r in SCORES.itertuples()]]
summary = pd.DataFrame({"parser A only": SCORES[SCORES.parser == "parser_a"][["WER", "cells"]].mean(),
                        "parser B only": SCORES[SCORES.parser == "parser_b"][["WER", "cells"]].mean(),
                        "routed": routed[["WER", "cells"]].mean()}).round(3)
print(summary)
print("pages sent to parser A:", sum(v == "parser_a" for v in chosen.values()))
U.check(summary.loc["WER", "routed"] <= summary.loc["WER", "parser B only"], "routing is at least as good as parser B everywhere")

# %% [markdown]
# ## 6 · Answers that are pictures (7')
#
# None of the 30 pages holds a chart. Here are 12 invented leaflets, 6 in Arabic and 6 in English, each with
# one question that only its chart answers. A **description** is text a vision model wrote about the page.
# A **page vector** is an embedding of the page's image. The value is then read **from the description** or
# **from the image**.
#
# **About these results.** They were recorded once, with one small vision model and one small page-embedding
# model (names in the file) on one T4 GPU. Nothing runs or downloads here. Twelve questions are a small
# sample: one question is 8 points, and 17 within one language.

# %%
from html import escape
from IPython.display import HTML, Image, display

CHARTS = json.loads((U.DATA / "charts" / "recorded_images.json").read_text(encoding="utf-8"))
LEAFLETS = {p["page"]: p for p in CHARTS["pages"]}
QUESTIONS = CHARTS["questions"]


def box(lang, *lines):
    """Show text in its own direction: Arabic from right to left."""
    display(HTML(f'<div dir="{"rtl" if lang == "ar" else "ltr"}" lang="{lang}" style="max-width:640px;text-align:start;margin-bottom:1em">'
                 + "".join(f"<div>{escape(x)}</div>" for text in lines for x in text.splitlines()) + "</div>"))


q = next(q for q in QUESTIONS if q["page"] == "L08")
display(Image(filename=str(U.DATA / "charts" / "leaflets" / "L08.png"), width=560))
box(q["lang"], q["question"])
box(q["lang"], LEAFLETS["L08"]["description"])

# %% [markdown]
# ✏️ **Exercise** · `found_at(questions, route, k)` counts the questions whose own leaflet is among the first
# `k` results. The place of the right leaflet is in `q["routes"][route]["rank"]`, and 1 is the first.

# %%
def found_at(questions: list[dict], route: str, k: int) -> int:
    # BEGIN SOLUTION
    return sum(q["routes"][route]["rank"] <= k for q in questions)
    # END SOLUTION


try:
    found_at(QUESTIONS, "description", 1)
except NotImplementedError:
    def found_at(questions, route, k):
        return sum(q["routes"][route]["rank"] <= k for q in questions)

GROUPS = {"Arabic": [q for q in QUESTIONS if q["lang"] == "ar"], "English": [q for q in QUESTIONS if q["lang"] == "en"], "all": QUESTIONS}
table = {}
for name, route in (("description", "description"), ("page vector", "page_vector")):
    for k in (1, 3):
        table[f"finds the page, {name}, top {k}"] = {g: f"{found_at(qs, route, k)}/{len(qs)}" for g, qs in GROUPS.items()} | {"chance": f"{k / len(LEAFLETS):.0%}"}
for name in ("description", "image"):
    table[f"right value, from the {name}"] = {g: f"{sum(q['routes']['from_' + name]['right'] for q in qs)}/{len(qs)}" for g, qs in GROUPS.items()} | {"chance": ""}
print(pd.DataFrame(table).T.to_string())
mean = lambda xs: sum(xs) / len(xs)
print(f"\nonce a page, to describe it: {mean([p['describe']['seconds'] for p in CHARTS['pages']]):.1f} s")
for name in ("description", "image"):
    print(f"each question, from the {name}: {mean([q['routes']['from_' + name]['seconds'] for q in QUESTIONS]):.2f} s")
U.check(found_at(QUESTIONS, "description", 3) == 12 and found_at(QUESTIONS, "page_vector", 1) == 8, "the counts agree with the recorded ranks")

# %% [markdown]
# For both value rows the model was given the right leaflet, so they measure reading, not finding.
#
# 🔍 Now read the six wrong answers from a description. For each one, does the description hold the right
# answer? Decide which model step failed: writing the description, or reading it.

# %%
for q in QUESTIONS:
    got = q["routes"]["from_description"]
    if not got["right"]:
        print(f"{q['page']} · right answer: \u2068{q['truth_shown']}\u2069 · model's answer: \u2068{got['answer']}\u2069")
        box(q["lang"], q["question"], LEAFLETS[q["page"]]["description"])

# %% [markdown]
# 🔍 Write one rule for this university's leaflets: which route finds the page, and which one gives the value?
# What would you measure before you trust it on your own Arabic pages?

# %% [markdown]
# ## ✱ Stretch · Repair the text layer and score it again
#
# Fold the presentation forms with NFKC and reverse the word order of every Arabic line of parser A. How
# close does the repaired text layer get on digital Arabic pages? What does it still lose?

# %%
try:
    # BEGIN SOLUTION
    def repair(text):
        out = []
        for line in unicodedata.normalize("NFKC", text).splitlines():
            out.append(" ".join(reversed(line.split(" "))) if re.search("[\u0600-\u06ff]", line) else line)
        return "\n".join(out)


    dig_ar = [p["page"] for p in PAGES if p["source"] == "digital" and p["lang"] == "ar"]
    print("repaired text layer, digital Arabic WER:", round(sum(wer(DOCS[p]["reference"], repair(DOCS[p]["parser_a"])) for p in dig_ar) / len(dig_ar), 3))
    # END SOLUTION
except NotImplementedError:
    print("(not attempted yet: the reference solution is in solutions/)")

# %% [markdown]
# ## Checkpoint
#
# 1. A scanned circular is indexed and never retrieved. What does the parse look like?
#    <details><summary>Answer</summary>Empty, or a header line: the text layer of an image holds nothing.</details>
# 2. Why normalise before scoring a parser?
#    <details><summary>Answer</summary>To score what the parser got wrong, not a spelling convention both sides could share.</details>
# 3. Why route by page type instead of picking the best parser on average?
#    <details><summary>Answer</summary>Each parser wins on a different kind of page; the average hides both wins.</details>
# 4. A description gives the wrong value for a chart. Which two steps can be at fault?
#    <details><summary>Answer</summary>The model that wrote the description misread the chart (2 of the 6 wrong answers here, L09 and L11), or the description was enough and the answering model misread it (the other 4). Compare the description with the picture to tell them apart.</details>
#
# **Carry forward.** `artifacts/D2_1/parsing_scores.json`: the parsing score per page type (LO3 evidence).
