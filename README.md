# DeepDive 🔎

An autonomous multi-agent research system built with **LangGraph** and the **OpenAI API**. Give it a question, and it plans sub-questions, researches them in parallel, writes a cited report, and **fact-checks its own output** against the sources it actually retrieved — looping back to revise itself if the fact-check fails.

Most "AI research agent" demos stop at "LLM + search tool + report." DeepDive adds the two pieces that actually matter in production: **parallel execution** and **a verification loop that can reject the agent's own work**.

## Why this project

Retrieval-augmented chatbots answer questions from a fixed knowledge base. DeepDive does something harder: it plans open-ended research, gathers evidence from the live web, and — instead of trusting its own synthesis — runs a separate critic agent that checks every claim against the actual retrieved sources before deciding the report is done. If the critic isn't satisfied, the report gets revised, up to a bounded number of times, so it can't loop forever.

## Architecture

```
                 ┌─────────┐
                 │ planner │  → breaks the query into 3-5 sub-questions
                 └────┬────┘
                      │ fan-out (LangGraph Send API)
        ┌─────────────┼─────────────┐
        ▼             ▼             ▼
  ┌───────────┐ ┌───────────┐ ┌───────────┐
  │researcher │ │researcher │ │researcher │  → search + summarize, in parallel
  └─────┬─────┘ └─────┬─────┘ └─────┬─────┘
        └─────────────┼─────────────┘
                      ▼ fan-in
               ┌─────────────┐
               │ synthesizer │  → merges findings into one cited report
               └──────┬──────┘
                      ▼
                 ┌─────────┐
                 │ critic  │  → checks every claim against the real sources
                 └────┬────┘
              verified │ not verified (revise, up to MAX_REVISIONS times)
                      ▼           ╲___________________╗
                 ┌──────────┐                          ║
                 │ finalize │◄═════════════════════════╝
                 └──────────┘
```

- **Planner**: decomposes the query into focused sub-questions (structured output via OpenAI tool calling).
- **Researcher**: one instance runs per sub-question, in parallel, via LangGraph's `Send` API. Each searches the web (Tavily if configured, DuckDuckGo otherwise — no key required) and grounds its summary strictly in what it retrieved.
- **Synthesizer**: merges all findings into a single markdown report with inline `[1] [2]` citations.
- **Critic**: independently re-checks each claim in the report against the source material. This is a separate LLM call with a different prompt, specifically instructed to be adversarial — it is not the same call that wrote the report grading its own homework.
- **Revision loop**: if the critic rejects the report, its notes are fed back into the synthesizer and the report is rewritten, bounded by `MAX_REVISIONS` so the graph always terminates.

## Setup

```bash
git clone <your-repo-url>
cd deepdive
pip install -r requirements.txt
cp .env.example .env   # then add your OPENAI_API_KEY
```

`TAVILY_API_KEY` is optional — without it, search falls back to DuckDuckGo automatically, so the whole project runs on just an OpenAI key.

## Usage

**Streamlit UI** (recommended — shows the plan, parallel research, and fact-check live as they happen):
```bash
streamlit run app.py
```

**Python API:**
```python
from deepdive.graph import build_graph

graph = build_graph()
result = graph.invoke({"query": "How does LangGraph handle parallel agent execution?", "revision_count": 0})
print(result["final_report"])
```

**Eval harness:**
```bash
python -m deepdive.eval.run_eval --out eval_results.json
```
Scores every run on two automated, no-extra-LLM-call metrics:
- **keyword coverage** — does the report actually address the topics a good answer should?
- **citation validity** — does every cited URL actually appear among the sources the researcher agents retrieved (catches the model citing a source it never looked at)?

## Testing

```bash
pytest -v
```
16 tests cover the Pydantic schemas, the search fallback logic, each agent in isolation (LLM calls mocked, so tests run offline and free), and — most importantly — the graph's control flow: parallel fan-out/fan-in, the revision loop actually re-invoking the synthesizer with the critic's notes, and the bounded `MAX_REVISIONS` cutoff so a stubborn critic can't create an infinite loop.

## Project structure

```
deepdive/
├── app.py                       # Streamlit UI, streams graph execution live
├── src/deepdive/
│   ├── config.py                 # env-driven settings
│   ├── schemas.py                 # Pydantic contracts for every agent's output
│   ├── tools.py                   # web search (Tavily → DuckDuckGo fallback)
│   ├── graph.py                   # LangGraph orchestration (the core of the project)
│   ├── agents/
│   │   ├── planner.py
│   │   ├── researcher.py
│   │   ├── synthesizer.py
│   │   └── critic.py
│   └── eval/
│       ├── dataset.py             # labeled eval questions
│       └── run_eval.py            # automated scoring
└── tests/                        # 16 tests, all LLM calls mocked
```

## Design decisions worth calling out (for interviews)

- **Structured output everywhere, no regex-parsing of LLM text.** Every agent boundary is a Pydantic model enforced through OpenAI tool calling (`with_structured_output`), so a malformed LLM response fails loudly instead of silently corrupting downstream state.
- **The critic is adversarial by design**, not a second opinion from the same call. It only sees the report and the raw source text — not the synthesizer's reasoning — so it can't just rubber-stamp its own work.
- **Bounded revision loop.** `MAX_REVISIONS` guarantees termination even if the critic never approves, which matters the moment this runs anywhere near production.
- **Search has a free, keyless fallback.** Anyone can clone this and run it with just an OpenAI key — it doesn't require a paid search API to be evaluated.
- **Every agent function accepts an injectable `llm`/`search_fn`.** That's what makes the whole test suite run offline, in under a second, without mocking at the HTTP layer.

## Possible extensions

- Swap the keyword-coverage eval metric for an LLM-as-judge score (the hook is already there in `run_eval.py`)
- Add a `human-in-the-loop` interrupt before finalizing, using LangGraph's checkpointer
- Persist reports to a vector store so repeated similar queries can reuse prior research
#
