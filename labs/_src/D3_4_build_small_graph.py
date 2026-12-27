# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "networkx>=3.4", "openai>=1.60", "python-dotenv>=1.0"]
# ///
# %% [markdown]
# # Lab 3.4 · A course graph and a compiled page
#
# Day 3 · Session 4 (Graphs and compiled pages) · 25 min.
#
# Two kinds of question defeat a single search. "Which courses must I pass before PHY 401?" is a chain that
# runs through four or five course pages. "What rules about the final examination must a student know?" is
# spread over seven articles. Both can be answered from knowledge built before the question is asked: a
# small graph of links, and a page of claims that a model writes from the sources. You build the first, and
# you check the second, because a page written in February can be wrong in November.
#
# **The model.** A free hosted model with a key; otherwise the scripted stand-in: without the graph it
# follows prerequisites page by page (`assistant_tools.standin_without_graph`, at most six searches); with the
# graph it makes one graph call. Steps 4 and 5 call no model.
#
# **Reference state.** `data/graph/courses.jsonl` (368 courses with credits and prerequisites, extracted
# from the course pages), `plans.jsonl`, `colleges.jsonl`, and `relationship_questions.jsonl` (10).
# `data/compiled/`: a page of 12 claims on the final examination, compiled as of 1 February 2026, the claims
# rebuilt later, 8 questions, and the facts each answer needs. **The course's author wrote these claims, in the
# form a model is asked for, and planted faults in them.** They show the method, not a model's skill.
#
# **Tasks**
# - [ ] 1 · Prerequisite edges in the course graph (5')
# - [ ] 2 · One graph query as a tool (4')
# - [ ] 3 · Ten questions, with and without the graph (3')
# - [ ] 4 · Check every claim of a compiled page (7')
# - [ ] 5 · A circular changes: rebuild and compare (6')
# - [ ] ✱ Stretch · A rule edge: transfer requirements
# - [ ] ✱ Stretch · With a key: compile the page with a model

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

import networkx as nx
import pandas as pd

import university as U
import assistant_tools as T

COURSES = U.jsonl("graph/courses.jsonl")
PLANS = U.jsonl("graph/plans.jsonl")
COLLEGES = U.jsonl("graph/colleges.jsonl")
QS = U.jsonl("graph/relationship_questions.jsonl")
SYSTEM = "You help students. Answer from the tools only. List every course code the answer needs."
PAGE = json.loads((U.DATA / "compiled" / "examinations.json").read_text(encoding="utf-8"))
print(U.model_mode(), "|", len(COURSES), "courses |", len(QS), "questions |", len(PAGE["claims"]), "claims")

# %% [markdown]
# ## 1 · Prerequisite edges in the course graph (5')
#
# `build_graph()` returns a `networkx.DiGraph` with a node per course, programme and college (attribute
# `kind`). The nodes, the `includes` edges (programme to course) and the `in` edges (programme to college)
# are supplied.
#
# ✏️ **Exercise** · Add the `requires` edges: one from each course to each of its direct prerequisites
# (`c["prereqs"]`), with `rel="requires"`. Mind the direction: the course requires the prerequisite.

# %%
def build_graph() -> nx.DiGraph:
    G = nx.DiGraph()
    for c in COLLEGES:
        G.add_node(c["college"], kind="college", name=c["name"], transfer_gpa=c["transfer_gpa"])
    for c in COURSES:
        G.add_node(c["code"], kind="course", title=c["title"], credits=c["credits"])
        if c["programme"]:
            G.add_node(c["programme"], kind="programme")
            G.add_edge(c["programme"], c["college"], rel="in")
    for row in PLANS:
        for code in row["courses"]:
            G.add_edge(row["programme"], code, rel="includes")
    # BEGIN SOLUTION
    for c in COURSES:
        for p in c["prereqs"]:
            G.add_edge(c["code"], p, rel="requires")
    # END SOLUTION
    return G


try:
    G = build_graph()
except NotImplementedError:
    G = nx.node_link_graph(U.reference("D3_4_graph"), edges="links")
U.save_reference("D3_4_graph", nx.node_link_data(G, edges="links"))
kinds = pd.Series(nx.get_node_attributes(G, "kind")).value_counts().to_dict()
print(kinds, "|", G.number_of_edges(), "edges")
U.check(kinds.get("course") == 368 and G.number_of_edges() == 1201, "368 courses and 1,201 links")
U.check(G.has_edge("PHY 401", "PHY 323"), "a course points to its prerequisite")

# %% [markdown]
# ## 2 · One graph query as a tool (4')
#
# ✏️ **Exercise** · `prerequisites_of(code, transitive)`: follow `requires` edges, all the way when
# `transitive` is true, one step otherwise. Return a sorted list, empty for a course with no prerequisite.
# `nx.descendants(graph, node)` gives every node that can be reached. The two other tools are supplied.

# %%
def edges(rel):
    return [(a, b) for a, b, d in G.edges(data=True) if d["rel"] == rel]


def prerequisites_of(code: str, transitive: bool = True) -> list[str]:
    """Prerequisites of a course from the course graph: direct ones, or all of them when transitive is true."""
    # BEGIN SOLUTION
    if code not in G:
        return []
    req = nx.DiGraph(edges("requires"))
    if code not in req:
        return []
    return sorted(nx.descendants(req, code)) if transitive else sorted(req.successors(code))
    # END SOLUTION


def programmes_including(code: str) -> list[str]:
    """Programmes whose study plan includes the course."""
    return sorted(a for a, b in edges("includes") if b == code)


def dependants_of(code: str) -> list[str]:
    """Courses that list this course as a direct prerequisite."""
    return sorted(a for a, b in edges("requires") if b == code)


try:
    first = prerequisites_of(re.findall(r"[A-Z]{3} \d{3}", QS[0]["q"])[-1])
    print(QS[0]["q"], "->", first)
    U.check(first == sorted(QS[0]["expect"]), "the whole prerequisite chain in one call")
    GRAPH_TOOLS = [prerequisites_of, programmes_including, dependants_of]
except NotImplementedError:
    GRAPH_TOOLS = None
    print("(not written yet)")

# %% [markdown]
# ## 3 · Ten questions, with and without the graph (3')
#
# Nothing to write. `standin_with_graph` makes one graph call per question; with a key, the hosted model
# chooses among the same tools by itself.

# %%
def run(tools, standin, label):
    rows = []
    for q in QS:
        r = U.run_agent(q["q"], tools, standin, system=SYSTEM, max_steps=7, budget=4000)
        rows.append({"qid": q["qid"], "kind": q["kind"], "mode": label, "correct": U.graded(r["answer"], q["expect"]),
                     "calls": len(r["calls"]), "tokens": r["tokens"]})
    return pd.DataFrame(rows)


WITHOUT = run([T.keyword_search], T.standin_without_graph, "search only")


def standin_with_graph(question: str, history: list) -> dict:
    codes = re.findall(r"[A-Z]{3} \d{3}", question)
    target = codes[-1]
    if not history:
        if "study plan" in question:
            return {"tool": "programmes_including", "args": {"code": target}}
        if "how many courses list" in question.lower():
            return {"tool": "dependants_of", "args": {"code": target}}
        return {"tool": "prerequisites_of", "args": {"code": target, "transitive": True}}
    found = json.loads(history[-1]["result"])
    if question.lower().startswith("must"):
        return {"answer": "yes" if codes[0] in found else "no"}
    if "how many" in question.lower():
        return {"answer": f"{len(found)} courses: " + ", ".join(found)}
    return {"answer": ", ".join(found)}


if GRAPH_TOOLS:
    WITH = run(GRAPH_TOOLS, standin_with_graph, "with graph")
else:
    WITH = pd.DataFrame(U.reference("D3_4_with"))
U.save_reference("D3_4_with", WITH.to_dict(orient="records"))
BOTH = pd.concat([WITHOUT, WITH])
TABLE = BOTH.pivot_table(index="kind", columns="mode", values="correct", aggfunc="mean").round(2)
print(TABLE, "\n")
print(BOTH.groupby("mode")[["correct", "calls", "tokens"]].mean().round(2))
BOTH.to_json(U.lab_dir("D3_4") / "graph_compare.json", orient="records")
U.check(WITH.correct.mean() > WITHOUT.correct.mean(), "the graph answers more relationship questions")

# %% [markdown]
# 🔍 Which kind of question did search alone get right? A graph earns its upkeep only for the questions
# that follow links; everything else stays with search.

# %% [markdown]
# ## 4 · Check every claim of a compiled page (7')
#
# Each claim of the page holds one rule (`text`), the page it came from (`source`), the exact words that
# state it (`quote`) and the date the rule took effect. Code can check three things, in this order:
#
# 1. the source is still in force on the day (`T.in_force(as_of)` returns the ids of the pages in force);
# 2. the quote is in the source, word for word (`source_text(claim)`);
# 3. every number in the claim is in its quote (`numbers(text)` returns a set).
#
# ✏️ **Exercise** · `check_claims(claims, as_of)` returns `{claim_id: problem}` with the first problem of each
# faulty claim: `"source not in force"`, `"quote not in source"` or `"number not in quote"`.

# %%
def source_text(claim: dict) -> str:
    return U.page(claim["source"])["text"]


def numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+", text))


for c in PAGE["claims"]:
    print(c["claim_id"], f"Article {c['article']}, {c['source']} |", c["text"])


# %%
def check_claims(claims: list[dict], as_of: str) -> dict[str, str]:
    # BEGIN SOLUTION
    current, problems = T.in_force(as_of), {}
    for c in claims:
        if c["source"] not in current:
            problems[c["claim_id"]] = "source not in force"
        elif c["quote"] not in source_text(c):
            problems[c["claim_id"]] = "quote not in source"
        elif numbers(c["text"]) - numbers(c["quote"]):
            problems[c["claim_id"]] = "number not in quote"
    return problems
    # END SOLUTION


# %%
# Check, with a safety net
try:
    ON_THE_DAY, PROBLEMS = check_claims(PAGE["claims"], PAGE["compiled_as_of"]), check_claims(PAGE["claims"], U.TODAY)
except NotImplementedError:
    ON_THE_DAY, PROBLEMS = U.reference("D3_4_claims")
U.save_reference("D3_4_claims", [ON_THE_DAY, PROBLEMS])
print("on", PAGE["compiled_as_of"], ON_THE_DAY)
print("on", U.TODAY, PROBLEMS)
U.check(len(ON_THE_DAY) == 2 and len(PROBLEMS) == 4, "2 faulty claims on the day the page was written, 4 today")

# %% [markdown]
# 🔍 One more claim is wrong, and no check above finds it. Read these three claims beside their sources.

# %%
for cid in ("C02", "C03", "C10"):
    c = next(c for c in PAGE["claims"] if c["claim_id"] == cid)
    print(cid, c["text"], "\n   source:", source_text(c).replace("\n", " ")[:620], "\n")

# %% [markdown]
# ## 5 · A circular changes: rebuild and compare (6')
#
# Nothing to write. Circular 2026-088 replaced Article 36 in August 2026. Rebuild only the articles with a
# faulty claim (the rebuilt claims are recorded, written by the author), then give the model three things to
# answer from: the top 5 of a search, all the current sources of the topic, or the page.

# %%
REBUILT = json.loads((U.DATA / "compiled" / "rebuilt_claims.json").read_text(encoding="utf-8"))
articles = sorted({c["article"] for c in PAGE["claims"]})
faulty = sorted({c["article"] for c in PAGE["claims"] if c["claim_id"] in PROBLEMS})
FIXED = [c for c in PAGE["claims"] if c["article"] not in faulty] + [c for c in REBUILT if c["article"] in faulty]
FIXED.sort(key=lambda c: c["claim_id"])
try:
    U.check(not check_claims(FIXED, U.TODAY), "no problem that code can find is left")
except NotImplementedError:
    pass

FACTS = json.loads((U.DATA / "compiled" / "facts.json").read_text(encoding="utf-8"))
SOURCES = T.current_sources(articles, U.TODAY)


def holds(text: str, fact: str) -> bool:
    """True when the text states the current rule, in English or in Arabic."""
    return any(U.graded(text, [form]) for form in FACTS[fact])


rows = []
for q in U.jsonl("compiled/questions.jsonl"):
    given = {"search, top 5": "\n\n".join(U.page(i)["text"] for i in T.search_rules(q, U.TODAY)),
             "all current sources": "\n\n".join(U.page(i)["text"] for i in SOURCES),
             "compiled page": T.claims_text(FIXED)}
    for way, text in given.items():
        missing = [f for f in q["needs"] if not holds(text, f)]
        rows.append({"qid": q["qid"], "kind": q["kind"], "way": way, "needed": len(q["needs"]),
                     "found": len(q["needs"]) - len(missing), "tokens": U.count_tokens(text), "missing": ", ".join(missing)})
WAYS = pd.DataFrame(rows)
order = ["search, top 5", "all current sources", "compiled page"]
print(WAYS.groupby(["way", "kind"])[["found", "needed"]].sum().unstack().loc[order], "\n")
print(WAYS.groupby("way")["tokens"].mean().round(0).loc[order], "\n")
print(WAYS[(WAYS.way == "compiled page") & (WAYS.missing != "")][["qid", "missing"]].to_string(index=False))

# %%
# What the page costs before anyone asks: tokens read and written, to build it and to rebuild one article
def build_tokens(as_of: str, arts: list[int], claims: list[dict]) -> dict:
    read = U.count_tokens(T.compile_input(T.current_sources(arts, as_of)))
    written = U.count_tokens([c for c in claims if c["article"] in arts])
    return {"read": read, "written": written, "total": read + written}


COST = {"build the page": build_tokens(PAGE["compiled_as_of"], articles, PAGE["claims"]),
        "rebuild Article 36": build_tokens(U.TODAY, [36], FIXED)}
print(pd.DataFrame(COST).T, "(tokens, estimated; the author's claims stand for the model's reply)")
saved = WAYS[WAYS.way == "all current sources"].tokens.mean() - WAYS[WAYS.way == "compiled page"].tokens.mean()
print(f"against sending all current sources, the page saves {saved:.0f} tokens a question:",
      f"it pays back its writing after {COST['build the page']['total'] / saved:.1f} questions, if tokens read and written cost the same")
(U.lab_dir("D3_4") / "compiled_compare.json").write_text(json.dumps({"ways": rows, "cost": COST}, ensure_ascii=False, indent=1), encoding="utf-8")

# %% [markdown]
# 🔍 The page is the shortest thing to read, and it is still wrong about one rule. All seven current sources
# fit in about a thousand tokens and lose nothing. When would you still keep the page?

# %% [markdown]
# ## ✱ Stretch · A rule edge: transfer requirements
#
# Add an edge from each course to its college through its programme, and answer "what GPA does a student
# need to transfer into the college that teaches X?" in one graph call. Compare with Lab 3.2's two searches.

# %%
try:
    # BEGIN SOLUTION
    def transfer_gpa_for(code: str) -> float | None:
        """Transfer GPA of the college that teaches the course."""
        prog = next((c["programme"] for c in COURSES if c["code"] == code), None)
        col = next((b for a, b in edges("in") if a == prog), None)
        return G.nodes[col]["transfer_gpa"] if col else None


    for q in U.jsonl("agent/multistep.jsonl")[:4]:
        code = re.findall(r"[A-Z]{3} \d{3}", q["q"])[0]
        print(code, transfer_gpa_for(code), "expected", q["expect"][0])
    # END SOLUTION
except NotImplementedError:
    print("(not attempted yet: the reference solution is in solutions/)")

# %% [markdown]
# ## ✱ Stretch · With a key: compile the page with a model
#
# The same instruction and the same sources go to the hosted model, and its claims go through your checks.
# Without a key this cell says so and stops.

# %%
if U.model_mode() == "live":
    try:
        reply = U.chat([{"role": "user", "content": T.compile_input(SOURCES)}])["content"]
        MINE = [dict(c, claim_id=f"M{n:02d}") for n, c in enumerate(json.loads(reply[reply.index("["): reply.rindex("]") + 1]), 1)]
        text = T.claims_text(MINE)
        print(len(MINE), "claims |", check_claims(MINE, U.TODAY) or "no problem found by code")
        print("facts missing:", [f for f in FACTS if not holds(text, f)] or "none")
    except NotImplementedError:
        print("(write check_claims first)")
    except (U.ModelUnavailable, ValueError, KeyError) as e:
        print("no usable page from the model:", type(e).__name__)
else:
    print("(no key: the recorded page above is the one to check)")

# %% [markdown]
# ## Checkpoint
#
# 1. Why does search alone fail on "all prerequisites, directly or indirectly"?
#    <details><summary>Answer</summary>Each page holds one link, so the chain needs one search per link. It breaks when one search misses its page, or when the budget ends first.</details>
# 2. The extraction that fed the graph missed one prerequisite. What happens?
#    <details><summary>Answer</summary>The graph answers with confidence and is wrong; the graph is only as good as the extraction, so test it against the pages.</details>
# 3. When is a graph not worth building?
#    <details><summary>Answer</summary>When questions rarely follow links: one-hop facts are cheaper with search.</details>
#
# 4. A compiled page passes all three checks. Is it right?
#    <details><summary>Answer</summary>Not surely. Code compares sources, words and numbers. It does not see a condition or an exception that the claim left out, so a person reads a sample of claims beside their sources.</details>
#
# **Carry forward.** `artifacts/D3_4/graph_compare.json` and `compiled_compare.json`, with Labs 3.1 to 3.3: the LO5 evidence.
