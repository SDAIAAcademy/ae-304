---
course: "Retrieval and Knowledge Engineering for Language Model Systems"
code: "AE-304"
version: "2027.8.0"
deck: "day3"
day: 3
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ae-304/slides/day3.html"
---

# Retrieval and Knowledge Engineering for Language Model Systems

## Day 3: Agentic search and knowledge

#### [day3#title] Agentic search and knowledge

*SDAIA Academy · Retrieval and Knowledge Engineering for Language Model Systems*

Day 3

AI Engineering Track · 4 teaching days + capstone day · 4 sessions · 4 labs · AE-304

#### [day3#agenda] Agentic search and knowledge

*Today*

- **Session 1 · Search as tools for an agent**: Listing, keyword and vector search as tools, described by when to use each, and the agent's choices read in its traces
- **Session 2 · Multi-step questions**: Search again from what you read, stop on an answer, a budget or a repeated query, and compare with one search
- **Session 3 · Assembling the context**: Which passages the model reads, how many and in which order: strongest first, weak and duplicate passages out, a token budget
- **Session 4 · Graphs and compiled pages**: A small graph for facts that are links, and a page of claims checked against its sources, both measured against search

#### [day3#review-day2] Which suite catches the problem?

*Review of Day 2*

**Question:** After a re-index, a student asks about the attendance rule and the assistant quotes the regulation's original text, which Circular 2025-118 amended. Which test should have caught it before release?

- A. The leak suite from the student account
- B. The staleness suite, which fails when the old answer comes first
- C. nDCG@10 on test set v1
- D. Word error rate on the 30 parsing pages

### Session 1: Search as tools for an agent

#### [day3#s1] Search as tools for an agent

*Session 1*

- Write search tools whose descriptions say when to use them
- Trace an agent's tool choices
- Judge a choice by its cost and its answer

Course map: Day 3 of 4, session 1 of 4

#### [day3#search-as-tools] Give the model search as tools, and it decides what to look for

*Search as tools*

> **Recap.** An agent is a model that calls tools in a loop: it names a function, your code runs it, and it reads the result.

- user: How many circulars did the university issue in 2025?
- tool call: `list_files("circulars/2025")`
- result: `["circulars/2025/2025-031-ar.md", ...]`
- final: The count and the circular numbers

- Not one search but a loop that calls search tools: agentic search
- It reads each result, then calls again or answers; the record is a trace
- Coding agents search files this way

#### [day3#three-tools] Three tools, each suited to one kind of question

*Three ways to search*

| Tool | Returns | Best for |
| --- | --- | --- |
| `list_files(folder)` | file names only | what exists, how many |
| `keyword_search(query, k)` | top pages, BM25 normalised | codes, circular numbers, names |
| `vector_search(query, k)` | top pages, dense e5 | paraphrases, the other language |

> **All three search Public pages only.** The Day 2 filter sits inside the tools, so no call can reach a Restricted page.

#### [day3#tool-descriptions] A tool description says when to call it, not only what it does

*The description is the interface*

```python
# file: assistant_tools.py
def keyword_search(query: str, k: int = 5) -> list[dict]:
    """Keyword search (BM25, Arabic normalised). Best for exact
    words: course codes such as "CSC 301", circular numbers such
    as "2025-118", article numbers and names. English or Arabic."""
```

- The model reads the docstring
- Examples of use beat a list of features
- A misleading description changes the choices

#### [day3#tool-loop] Call the model, run the tool it asks for, append the result, repeat

*The loop in twelve lines*

```python
# file: university.py · run_agent, simplified
messages = [system, {"role": "user", "content": question}]
for step in range(max_steps):
    reply = chat(messages, tools=schemas)
    if not reply.tool_calls:
        return reply.content                      # the answer
    for call in reply.tool_calls:
        result = TOOLS[call.name](**call.args)
        result = json.dumps(result)[:budget_chars] # the context budget
        messages.append(tool_message(call.id, result))
return "step budget spent"
```

> **Recap.** A token is the piece of text a model reads and is priced by; every call resends all the messages.

#### [day3#read-the-traces] Where did the answers go wrong?

*Fifteen questions, three tools*

| Best tool | Questions | Right tool | Correct | Tokens |
| --- | --- | --- | --- | --- |
| list_files | 5 | 1.0 | 1.0 | 1,454 |
| keyword_search | 5 | 1.0 | 0.8 | 1,226 |
| vector_search | 5 | 1.0 | 0.4 | 1,212 |

Run by a stand-in: a script that follows rules, not a model.

> **Read the trace before blaming the agent.** The choice was right; e5 returned the wrong pages for short paraphrases. That is a Day 1 problem showing up in Day 3.

#### [day3#choice-has-a-cost] Two ways to count the 2025 circulars

*Judge a choice by its cost and its answer*

- **Listing for a count.** One call: the count is exact.
- **Search for a count.** The count is capped at k, and every page is paid for.

> **Takeaway.** Log the tool, the calls and the tokens. A wrong tool can cost fewer tokens and still miscount.

#### [day3#check-tool-choice] Which tool should the assistant call first?

*Checkpoint*

**Question:** A student asks: "Is there extra time in exams for students who need it?" The rule speaks of "additional examination time". Which first call is best?

- A. list_files("regulations")
- B. keyword_search with the question as written
- C. vector_search with the question as written
- D. read_file on every article of the examination chapter

#### [day3#lab-3-1] Three search tools and a traced agent

Lab 3.1 · 25 min

Expose file listing, keyword search and vector search as tools, run 15 questions through a tool-calling loop and read the traces: which tool, how many calls, how many tokens, and whether the answer was right.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-304/blob/main/labs/D3_1_expose_file_listing.ipynb)

- [ ] The file tree, and listing it (5 min)
- [ ] Keyword and vector search as tools (7 min)
- [ ] Fifteen questions through the loop (6 min)
- [ ] Read the traces: choice, calls, answer (7 min)
- [ ] ✱ Stretch: A misleading description

### Session 2: Multi-step questions

#### [day3#s2] Multi-step questions

*Session 2*

- Write an iterative search loop with stop rules
- Compare single-shot and iterative search on accuracy, searches and tokens
- Set a search budget from the evidence

Course map: Day 3 of 4, session 2 of 4

#### [day3#two-hop-questions] A two-hop question: the first page only tells you what to look for next

*Multi-step questions*

1. **Question** What GPA do I need to transfer into the college that teaches CLS 334?
2. **Hop 1** the course page names the College of Health Sciences
3. **Hop 2** that college's handbook: at least 4.00 out of 5.00

> **What goes wrong.** One search returns the course page and another college's rule, and the answer quotes the wrong GPA.

#### [day3#iterative-loop] Iterative search: search, read, then search again or answer

*Search again from what you read*

```python
# file: Lab 3.2 · step 2
notes, asked = [], set()
while True:
    d = decide(question, notes)             # the model, or the stand-in
    if "answer" in d:
        return d["answer"]
    q = d["search"]
    if q in asked or len(notes) >= max_searches:
        return decide(question, notes, final=True)["answer"]
    asked.add(q)
    notes.append({"query": q, "top": hybrid_search(q, 3)})
```

The **decider** is the model, or the stand-in. Three stop rules: an answer, a repeated query, a spent budget.

#### [day3#iterative-trace] How should each search be worded?

*The same question, three searches*

- search 1: What minimum GPA does a student need to transfer into the college that teaches CLS 334?
- notes: no course page in the top 3
- search 2: `CLS 334 course description`
- notes: CLS 334 · offered by the College of Health Sciences
- search 3: `College of Health Sciences handbook admission by transfer`
- answer: At least 4.00 out of 5.00 (College of Health Sciences)

#### [day3#single-against-iterative] Does searching again earn its tokens?

*One search against several · stand-in run*

| Ten two-hop questions | Accuracy | Searches | Tokens read |
| --- | --- | --- | --- |
| Single-shot (one search), top 5 | 0.7 | 1.0 | 1,114 |
| Iterative, up to 4 searches | 0.9 | 2.1 | 2,363 |

> **Honest reading.** Single-shot already answers 7 of 10, because a top 5 with long excerpts often holds both hops. Iteration earns its cost on the rest.

#### [day3#search-budget] A search budget is a stop rule you set from evidence

*When to stop*

- **3 of 5** three-hop questions answered with 2 searches
- **3 of 5** with 4 searches

Doubling the budget bought nothing on these five: the misses fail for another reason. Look at their traces before raising the budget.

#### [day3#check-iterative] What should the decider search next?

*Checkpoint*

**Question:** Question: "How many credit hours is the first prerequisite of CHM 423?" The first search returned the CHM 423 course page, which lists "Prerequisite: CHM 301". What is the best next search?

- A. The question again, as written
- B. "credit hours prerequisite"
- C. No search: answer with the hours on the CHM 423 page
- D. "CHM 301 course description credit hours"

#### [day3#lab-3-2] Single-shot against iterative search

Lab 3.2 · 25 min

Answer ten two-hop questions with one search and with an iterative loop that searches again from what it read, and compare accuracy, searches and tokens.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-304/blob/main/labs/D3_2_compare_single_shot.ipynb)

- [ ] Single-shot: one search, then answer (5 min)
- [ ] The iterative loop and its stop rules (9 min)
- [ ] Ten questions both ways (6 min)
- [ ] Accuracy, searches and tokens (5 min)
- [ ] ✱ Stretch: Three hops

### Session 3: Assembling the context

#### [day3#s3] Assembling the context

*Session 3*

- Measure how an answer depends on where the answering passage sits in the context
- Assemble a context strongest first, without weak or duplicate passages, within a token budget
- Compare context designs on correct citations and tokens, by language

Course map: Day 3 of 4, session 3 of 4

#### [day3#context-is-assembled] Search hands over a ranking; the model reads a context you assemble

*Between search and model*

1. **Ranking** the fused top 30 of Day 1
2. **Assembly** which passages, how many, in which order
3. **Context** what the model reads, and pays for

> **Three decisions, three measurements.** Each one changes the answer even when retrieval found the right page.

#### [day3#window-is-not-reading] A context window is the most tokens a model accepts, not what it reads well

*Long contexts*

- **The published finding.** Answers are best when the relevant passage is at the start or the end of the context, and worst in the middle: a position effect, also in long-context models.
- **What it means for the assistant.** The top 20 pages are about 4,000 tokens. The answering page lands wherever search put it, often not first.

> **What goes wrong.** "The window holds 128,000 tokens, so send everything" adds distractors, passages that do not answer, and pays for them on every call.

#### [day3#answering-page-moved] Move one page through the context: how often is it cited?

*Position, measured · stand-in run*

| Item | Value |
| --- | --- |
| position 1 | 0.85 |
| position 5 | 0.45 |
| position 10 | 0.30 |
| position 15 | 0.30 |
| position 20 | 0.55 |

20 questions of test set v1. Each context: the answering page and the same 19 pages that do not answer.

#### [day3#standin-reader] The stand-in reader is a script written after the finding, not a model

*Know your instrument*

| Part of the context | What the stand-in reads |
| --- | --- |
| First 600 estimated tokens | every word |
| Last 300 estimated tokens | every word |
| Everything between | each title and first 20 words |
| Its choice | the earliest passage within 80% of the best match |

> **What we may claim.** The lab shows how to measure position. With a key, it measures your model.

#### [day3#strongest-first] Search order or reranker order?

*Order*

- **Fusion** orders pages by how much two searches agree
- **The cross-encoder** of Day 1 reads the question and the page together
- So its order, strongest first, is closer to "which page answers this"

| Answering page in first place | Questions |
| --- | --- |
| Search order (RRF) | 12 of 20 |
| Reranker order | 16 of 20 |

#### [day3#weak-passages-cost] Every weak passage is a distractor you also pay for

*How many passages*

- **A floor.** Leave out passages whose reranker score is below a threshold.
- **No copies.** Leave out near-duplicates, such as the copied circulars of Day 2.
- **A budget.** Stop adding passages before the context passes a token budget.

> **The order of the checks.** Floor first, then strongest first, then copies, then the budget: the budget is spent on the best passages.

#### [day3#assemble-code] Assembly is fifteen lines: filter, sort, skip copies, stop at the budget

*Assembly in code*

```python
# file: Lab 3.3 · assemble
def assemble(ranked, scores, floor=-3.0, budget=900):
    candidates = sorted((p for p in ranked[:30]
                         if scores.get(p, float("-inf")) >= floor),
                        key=lambda p: -scores[p])
    kept, used = [], 0
    for p in candidates:
        text = passage_text(p)
        if any(near_duplicate(text, passage_text(k)) for k in kept):
            continue
        n = count_tokens(text)
        if used + n > budget:
            break
        kept.append(p)
        used += n
    return kept
```

#### [day3#four-designs] What does each change to the context buy?

*Four contexts, measured · stand-in run*

| Context design, 20 questions | Correct citation | Passages | Tokens |
| --- | --- | --- | --- |
| A · top 20, search order | 0.55 | 20 | 3,968 |
| B · top 20, strongest first | 0.75 | 20 | 3,968 |
| C · top 5, search order | 0.55 | 5 | 900 |
| D · assembled, budget 900 | 0.75 | 3.75 | 588 |

Order does the work; assembly keeps the gain at a seventh of the tokens. "Correct": the reader cited a page graded 3.

#### [day3#floor-by-slice] Who loses when the floor is too high?

*Read the slices*

| Correct citation | A · top 20 | D · assembled |
| --- | --- | --- |
| English (11) | 0.64 | 0.91 |
| Arabic (5) | 0.80 | 0.80 |
| Dialect (4) | 0.00 | 0.25 |

**3 of 20** answering pages dropped by a floor of 0.0: two in dialect, one in Arabic

> **Takeaway.** Too high a floor drops answers for the questions search already serves worst. Set it, and the budget, from the test set by slice.

#### [day3#check-context-order] Which change should come first?

*Checkpoint*

**Question:** The assistant sends the top 20 passages in search order, about 4,000 tokens. Traces show the answering page is in the context for 18 of 20 failed questions, usually in the middle, and the answer cites another page.

- A. Send the top 50 so the answering page is never missed
- B. Move to a model with a one-million-token window
- C. Train the model further on the university's regulations
- D. Order by reranker score, drop passages below a floor, and cap the budget

#### [day3#lab-3-3] Where the evidence sits in the context

Lab 3.3 · 25 min

Move the answering page through a context of 20 passages and measure how often the reader still cites it, then assemble contexts strongest first with weak and duplicate passages left out, and compare four designs on correct citations and tokens.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-304/blob/main/labs/D3_3_assemble_context.ipynb)

- [ ] The context you send (4 min)
- [ ] Move the answering page (6 min)
- [ ] Assemble: strongest first, weak and duplicates out, a budget (7 min)
- [ ] Four contexts, one table (5 min)
- [ ] A rule for the assistant (3 min)
- [ ] ✱ Stretch: Tokens against correct citations, budget by budget

### Session 4: Graphs and compiled pages

#### [day3#s4] Graphs and compiled pages

*Session 4*

- Build a small course graph and query it with tools
- Compare relationship answers with and without the graph
- Check a compiled page against its sources, and decide when plain search is better

Course map: Day 3 of 4, session 4 of 4

#### [day3#facts-that-are-links] Which page answers these?

*Questions about links*

- "Which courses must I pass, **directly or indirectly**, before PHY 401?"
- "How many courses list CSC 201 as a prerequisite?"
- "Which study plans include DSC 223?"

> **The shape of the answer.** A chain or a set from many pages. Search finds pages; a knowledge graph stores the links.

#### [day3#small-graph] 368 courses, 30 programmes and 6 colleges, joined by 1,201 links

*The course graph*

1. **course** PHY 401
2. **requires** its direct prerequisites
3. **requires** theirs, to UNI 105

- **Nodes** are things; edges are the links between them
- Three kinds: `requires` (course to course), `includes` (programme to course), `in` (to college)
- A college node carries its transfer GPA
- NetworkX in memory; Neo4j or SQL at scale

#### [day3#graph-queries-as-tools] Ask for a chain, not a page

*Graph tools*

```python
# file: Lab 3.4 · three tools
def prerequisites_of(code: str, transitive: bool = True) -> list[str]:
    """Prerequisites of a course: direct ones, or all of them."""

def dependants_of(code: str) -> list[str]:
    """Courses that list this one as a direct prerequisite."""

def programmes_including(code: str) -> list[str]:
    """Programmes whose plan includes the course."""
```

#### [day3#graph-results] Ten questions about links: what does the graph change?

*With and without the graph · stand-in run*

| Question kind | Search only | With the graph |
| --- | --- | --- |
| All prerequisites (3) | 0.0 | 1.0 |
| Dependants (2) | 0.0 | 1.0 |
| Must X come before Y (2) | 0.0 | 1.0 |
| Plans that include a course (3) | 1.0 | 1.0 |
| Mean calls, mean tokens | 2.2, 4,281 | 1.0, 307 |

#### [day3#when-a-graph] Build a graph for the relationships users ask about, not for the whole corpus

*When a graph earns its place*

- **Worth it.** Prerequisite chains, which plan includes what: few kinds of link, asked often.
- **Not worth it.** "What are the rules on appeals?": search finds the passage.

> **Takeaway.** Keep it small, and check it against its sources.

#### [day3#compiled-page] "What rules about the final examination must a student know?"

*Answers spread over many pages*

1. **The answer** is spread over seven articles
2. **Search, top 5** brings two
3. **Written ahead** a model reads all seven and writes one page

> **A compiled page** is written by a model before anyone asks, and rewritten when a source changes.

#### [day3#claim-with-source] How could code check this claim a year from now?

*Building the page, claim by claim*

"A student whose absences exceed 20% may not sit the final examination."

1. **Sources** only versions in force
2. **Claims** each with its source, exact quote and start date
3. **Checks** code tests claim against source
4. **Index** with the strictest access label of its sources; answers cite the source

#### [day3#claims-go-stale] Four claims of another page: which do you trust?

*Keeping it true · faults written for this slide*

| Claim | Stored quote | Check finds |
| --- | --- | --- |
| Summer term: at most 8 credit hours | "no more than 8 credit hours" | **Source replaced**: now 10 |
| Appeals are answered in a week | "replies within a week" | **Quote not in the source** |
| Cooperative training: after 100 hours | "at least 90 credit hours" | **Number not in the quote** |
| Transfer after 30 credit hours | "at least 30 credit hours" | **Nothing.** The minimum GPA is left out: a person reads a sample |

#### [day3#compiled-or-search] Three things to answer from: which holds the most rules?

*Measured · page and faults written by the course's author*

| Given to the model | Rules found, 4 broad questions | 4 single-rule | Tokens each |
| --- | --- | --- | --- |
| Search, top 5 | 6 of 16 | 4 of 4 | 699 |
| All seven current sources | 16 of 16 | 4 of 4 | 1,038 |
| Compiled page, rebuilt | 15 of 16 | 3 of 4 | 324 |

This shows the method, not a model's skill.

> **Count the upkeep.** 2,373 tokens to write, 429 to rebuild one article. Prefer plain search for one-passage questions, fast-changing sources and rare topics.

#### [day3#check-graph] Which question does the graph answer best?

*Checkpoint*

**Question:** The assistant has search tools and a small graph of courses, plans and prerequisites. Which question gains most from the graph?

- A. "Must I pass PHY 112 before PHY 401?"
- B. "What does the regulation say about appealing a grade?"
- C. "How many circulars were issued in 2024?"
- D. "What is the description of CSC 301?"

#### [day3#lab-3-4] A course graph and a compiled page

Lab 3.4 · 25 min

Complete a small course graph and answer ten relationship questions with and without it. Then check every claim of a compiled page against its sources, rebuild what a circular changed, and compare the page with search and with sending all the sources.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-304/blob/main/labs/D3_4_build_small_graph.ipynb)

- [ ] Prerequisite edges in the course graph (5 min)
- [ ] One graph query as a tool (4 min)
- [ ] Ten questions, with and without the graph (3 min)
- [ ] Check every claim of a compiled page (7 min)
- [ ] A circular changes: rebuild and compare (6 min)
- [ ] ✱ Stretch: A rule edge for transfer requirements; with a key, compile the page with a model

#### [day3#wrap-up] Three things to keep

*Day 3 · wrap-up*

- **Tools need descriptions.** Say when to call each one; log the choice, the calls and the tokens.
- **Iterate with stop rules.** An answer, a budget, a repeated query. Compare with one search on accuracy and tokens.
- **Assemble, or build ahead.** Strongest first, weak passages out. Graphs and compiled pages need their claims checked.

#### [day3#next] Day 4: Structured data and diagnosis

*Next*

Tomorrow: statistical questions over the enrolment warehouse, two ways to let a model ask it, what a question costs and how fast a change becomes searchable, and twenty failures traced to the part that caused them.
