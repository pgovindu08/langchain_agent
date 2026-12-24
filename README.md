# Crash Copilot – Tennessee Crash Analysis Workflow

Crash Copilot answers questions about Tennessee police crash reports in plain English, for example:

- "Which county has the most crashes?"
- "What share of fatal and serious crashes on 55+ mph two-way roads happen on curves, by county?"
- "How does weather relate to crash severity in Knox County in January 2024?"

It is a [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview) workflow of AI agents and plain-code checks. The AI agents decide what to look up and explain the results. All numbers are calculated by SQL queries on a DuckDB database, never by the AI.

## How it works

```
question
   │
   ▼
Router ──(out of scope)──► "The database does not have …"
   │
   ▼
Planner ── writes and runs SQL (read-only) on the crash database
   │
   ▼
Validation gate ── plain-code checks; sends the planner back up to 3 times
   │
   ▼
Analysis ── descriptive stats, plus the weather agent and news agent when needed
   │
   ▼
Narrator ── writes the answer from the numbers only
   │
   ▼
Checks ── numbers check (code), causal wording and scope checks (AI);
          sends the narrator back up to 2 times
   │
   ▼
answer
```

| Step | Type | File |
|---|---|---|
| Router | AI agent | `src/agents/router.py` |
| Planner | AI agent with SQL tools | `src/agents/planner.py` |
| Validation gate | Code | `src/agents/validation.py` |
| Analysis | AI agent with stats tools | `src/agents/analysis.py` |
| Weather agent | AI agent | `src/agents/weather.py` |
| News agent | AI agent (NewsAPI) | `src/agents/news_article.py` |
| Narrator | AI agent | `src/agents/narrator.py` |
| Checks | Code + AI agents | `src/agents/checks.py` |
| Wiring of all steps | LangGraph graph | `src/graph.py` |

## Project layout

```
langchain_workflow/
├── get_database.py        # downloads the database from Hugging Face
├── requirements.txt       # Python libraries
├── .env.example           # template for your API keys
├── langgraph.json         # tells `langgraph dev` which graphs exist
└── src/
    ├── graph.py           # the full workflow (crash_copilot_graph)
    ├── state.py           # the shared state passed between steps
    ├── db.py              # read-only DuckDB connection with a query timeout
    ├── db_structure.py    # catalog of tables, columns, joins and gotchas
    ├── news_client.py     # NewsAPI client
    └── agents/            # one file per agent (see table above)
```

## Before you start

You need:

1. **Python 3.12** (check with `python3 --version`).
2. **Claude Code**, installed and signed in. The default model runs Claude through the Claude Code command-line tool, so the `claude` command must work in your terminal. See the [Claude Code docs](https://docs.claude.com/en/docs/claude-code/overview). If you don't want to use Claude Code, see [Choosing a model](#choosing-a-model).
3. About **1.5 GB of free disk space** for the database.
4. Optional API keys (all have free tiers):
   - [NewsAPI](https://newsapi.org) – for the news agent
   - [LangSmith](https://smith.langchain.com) – to see traces of each run
   - [Groq](https://console.groq.com) or [Anthropic](https://console.anthropic.com) – only if you switch the planner's model

## Setup

### 1. Get the code

```bash
git clone https://github.com/pgovindu08/langchain_agent.git
cd langchain_workflow
```

### 2. Create a virtual environment and install the libraries

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Download the database

The database (`crash_reports_2023_2026.duckdb`, about 1.2 GB) is **not stored in this repo**. It is hosted on Hugging Face at [`pgovindu/crash-reports-duckdb`](https://huggingface.co/datasets/pgovindu/crash-reports-duckdb), and `get_database.py` downloads it for you.

Run this **from the project's top folder** (the one with `get_database.py`), because the code expects the database file there:

```bash
python get_database.py
```

When it finishes, you should see `crash_reports_2023_2026.duckdb` next to `get_database.py`.

> If the download says you are not authorized, the dataset is private. Ask the project owner for access, then sign in once with `huggingface-cli login` and run `python get_database.py` again.

### 4. Add your API keys

```bash
cp .env.example .env
```

Open `.env` and fill in the keys you have. Leave the others empty. `.env` is in `.gitignore`, so your keys are never committed.

| Setting | Needed? | What it does |
|---|---|---|
| `PLANNER_MODEL` | Optional | `claude_cli` (default), `groq` or `anthropic` |
| `GROQ_API_KEY` | Only if `PLANNER_MODEL=groq` | Groq model for the planner |
| `ANTHROPIC_API_KEY` | Only if `PLANNER_MODEL=anthropic` | Claude API model for the planner |
| `NEWSAPI_API_KEY` | Optional | News agent; without it, news lookups are skipped with an error message |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY` | Optional | Sends traces of each run to LangSmith |

## Running the workflow

### Option A: LangGraph Studio (recommended)

```bash
langgraph dev
```

This starts a local server and opens LangGraph Studio in your browser. Pick **`crash_copilot_graph`** from the graph list and type a question in the chat box. You can watch each step run in the Graph view.

`langgraph.json` also lists each agent on its own (`router_agent`, `planner_agent`, `weather_agent`, …) so you can test one agent at a time.

### Option B: Command line

```bash
python src/graph.py
```

This runs one example question ("Which county in TN has the most number of crashes?") and prints the answer, followed by a timing report for each step. To ask your own question from Python:

```python
from graph import graph   # run from inside src/

result = graph.invoke({"question": "Which county has the most crashes?"})
print(result["answer"])
```

## Choosing a model

Every agent uses Claude through Claude Code by default (`ChatClaudeCli` in `src/agents/claude_cli_patches.py`). The planner's model can be switched in `.env` without editing code:

```
PLANNER_MODEL=groq         # needs GROQ_API_KEY
PLANNER_MODEL=anthropic    # needs ANTHROPIC_API_KEY
```

## About the data

- **Source:** Tennessee police crash reports, organized following the MMUCC 6th Edition.
- **Dates:** 2023-01-01 to 2026-03-31. About 624,000 crashes, 1.24 million vehicles and 1.97 million person records.
- **Weather:** hourly ERA5 weather matched to each crash, available **through 2025-12-31 only**. Crashes in 2026 have no weather data.
- **Not in the database:** traffic volume (AADT), vehicle-miles traveled and road segment data, so the workflow cannot calculate crash *rates* per mile or per vehicle.
- The database is always opened **read-only**. Nothing in the workflow can change it.

`src/db_structure.py` describes every table and column and lists common counting mistakes (for example, counting vehicle rows instead of crashes).

## Troubleshooting

| Problem | Fix |
|---|---|
| `IO Error: Cannot open file … crash_reports_2023_2026.duckdb` | The database isn't in the project's top folder. Run `python get_database.py` from there. |
| `Could not set lock on file` | Another program (for example the DuckDB CLI) has the database open for writing. Close it. |
| `claude: command not found` or the model never answers | Install Claude Code and sign in, or set `PLANNER_MODEL` to `groq` or `anthropic`. |
| `NEWSAPI_API_KEY is not set` | Add the key to `.env`, or ignore it: only news lookups are affected. |
| Studio shows no trace until the run ends | Watch the Graph view during the run; traces appear in LangSmith as steps finish. |

## Data access

The crash data comes from Tennessee police reports. Please use it for this research only and don't re-share the database without the project owner's permission.
