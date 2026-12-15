"""Figures for one Day 1 slide (Session 3): a character n-gram baseline, the cheapest search with no model,
next to the two embedding models on test set v1.

    uv run python _tools/char_ngram_baseline.py      (from labs/)

TF-IDF over character 2- to 4-grams of the normalised text of every Public page (title and text), each word
padded with spaces, sublinear term frequency, cosine similarity. Reads the committed corpus and test set v1;
writes nothing. Deterministic.
"""

from __future__ import annotations

import math
import os
import sys
from collections import Counter
from pathlib import Path

LABS = Path(__file__).resolve().parents[1]
os.chdir(LABS)
sys.path.insert(0, str(LABS))

import university as U  # noqa: E402


def grams(text: str) -> Counter:
    c = Counter()
    for w in U.normalise(text).lower().split():
        w = f" {w} "
        for n in (2, 3, 4):
            c.update(w[i:i + n] for i in range(len(w) - n + 1))
    return c


def main() -> None:
    pages = U.public_pages()
    tf = {p["page_id"]: grams(p["title"] + " " + p["text"]) for p in pages}
    df = Counter(g for c in tf.values() for g in c)
    idf = {g: math.log(len(pages) / d) + 1 for g, d in df.items()}

    def vec(c: Counter) -> dict:
        v = {g: (1 + math.log(n)) * idf.get(g, 0.0) for g, n in c.items() if g in idf}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {g: x / norm for g, x in v.items()}

    vecs = {pid: vec(c) for pid, c in tf.items()}
    post: dict = {}
    for pid, v in vecs.items():
        for g, x in v.items():
            post.setdefault(g, []).append((pid, x))
    queries, qrels = U.testset("v1")
    run = {}
    for q in queries:
        score = Counter()
        for g, x in vec(grams(q["text"])).items():
            for pid, y in post.get(g, []):
                score[pid] += x * y
        run[q["query_id"]] = [pid for pid, _ in score.most_common(10)]
    by_lang = U.evaluate(run, queries, qrels, by="lang")
    by_type = U.evaluate(run, queries, qrels, by="type")
    print("char 2-4-gram TF-IDF, test set v1")
    print("nDCG@10 ar", by_lang.loc["ar", "nDCG@10"], "| en", by_lang.loc["en", "nDCG@10"],
          "| recall@10 all", by_lang.loc["all", "recall@10"], "| dialect recall@10", by_type.loc["dialect", "recall@10"])
    print(by_lang.to_string())
    print(by_type.to_string())


if __name__ == "__main__":
    main()
