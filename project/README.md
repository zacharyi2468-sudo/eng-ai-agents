# Submission (Zachary Ibrahim, team `zai`)

- **Demo video:** [CS370Demo.mp4](https://drive.google.com/file/d/1PauPEA6B67qSxSRVybBaW_JM-1KhIpFn/view?usp=sharing)
- **Lake exports (shared Google Drive folder):** [https://drive.google.com/drive/folders/18J_RDL2JTNUZkvuy1xbwvm3fby9pStm-?usp=drive_link](https://drive.google.com/drive/folders/18J_RDL2JTNUZkvuy1xbwvm3fby9pStm-?usp=drive_link)
  - `zai-261`: Submission 1, the kDB built from the 30 papers (git commit `24e4be6`)
  - `zai-269`: Submission 2, after one ingest of LIBERO-Plus (2510.13626)
- **Findings report (Submission 2):** [FINDINGS.md](FINDINGS.md), with the full list of changed rows and pages in
  [FINDINGS-appendix-rows.md](FINDINGS-appendix-rows.md)
- The kDB bundle (ontology, papers, annotated PDFs) is in [`kdb/`](kdb/); team ontology extensions
  are in [`ontology-ext/`](ontology-ext/).

To check an export: `uv run okf-restore "<Drive folder>/zai-269" restored`

# Physical AI kDB agent

A Pydantic AI agent that reads the 30 VLA papers into a grounded knowledge base (kDB) and answers
questions from it with cited, highlighted evidence. Commands:

| command | what it does |
|---|---|
| `kdb ingest <pdf>` | reads one paper and writes its papers, models, datasets, trained_on, results and contested rows |
| `kdb ask "<question>"` | answers from the lake only, citing a row and evidence entry for every sentence; refuses when the lake has no answer |
| `kdb ask ... --show` | renders each cited region with its highlight to `show/<time>/*.png` and opens them |
| `kdb ask ... --save` | files the answer as an `analyses` row, then runs okf-validate and okf-ground on it |
| `kdb history [id]` | lists earlier questions (SQLite `history.sqlite`), with the kDB commit and lake snapshot used |
| `kdb status` | rows per table, the current lake snapshot, the papers done and still to do |
| `kdb export <folder>` | exports the lake for submission |

## Run it, step by step

You need [uv](https://docs.astral.sh/uv/), git, and an OpenRouter key. No GPU.

### 1. Setup (10 minutes)

```bash
cd project                     # your course repo's project/ folder, which holds this code
uv sync
uv run pytest                  # 20 tests, offline; the first run downloads DuckDB's ducklake extension
cp kdb.toml.example kdb.toml
```

OpenRouter: make a key at openrouter.ai/keys. Free models allow **50 requests a day** until you have
bought $10 of credits once, then **1,000 a day**. The full build needs several hundred requests, so
buy the $10 once, and **set a credit limit on the key** (the project rules require it for any paid
use). Then pick a free model that supports tool calling
(<https://openrouter.ai/models?q=free&supported_parameters=tools>) and put its id and context size in
`kdb.toml`. Avoid `openrouter/free`, which picks a different random model for every request.

```bash
export OPENROUTER_API_KEY=sk-or-...     # Windows PowerShell: $env:OPENROUTER_API_KEY="sk-or-..."
```

### 2. Papers, lake, seed ontology

```bash
uv run python scripts/get_papers.py     # the 31 PDFs at the required arXiv versions -> kdb/papers/
uv run kdb lake init --team <your-id>   # your id: lowercase letters, digits, hyphens (e.g. your UCID)
uv run okf-seed kdb                     # seed ontology; needs the ten seed papers
git add kdb ontology-ext kdb.toml && git commit -m "kDB: seed ontology"   # kdb/ lives in your course repo
uv run okf-validate kdb && uv run okf-ground kdb
```

### 3. Try one paper first (a few minutes)

```bash
uv run kdb ingest kdb/papers/2306.03310.pdf --max-pages 4
uv run kdb status
uv run okf-validate kdb && uv run okf-ground kdb
```

If the model fails to answer in the expected format, try another free model, or set
`output_mode = "prompted"` in kdb.toml. If you see "the server cut the prompt", lower
`pages_per_chunk` to 2 or check `context`.

### 4. Build the kDB from the 30 papers (hours; resumable)

```bash
uv run python scripts/build_all.py
```

It ingests in a sensible order, skips papers already in the lake, commits `kdb/` after each paper,
runs okf-validate and okf-ground, and logs to `build.log`. If it stops (rate limit, network), run it
again. Push to GitHub now and then (`git push`) so your progress is saved. Leave the laptop plugged in and awake.

### 5. Check and try questions

```bash
uv run okf-validate kdb && uv run okf-ground kdb
uv run kdb ask "Which datasets was OpenVLA trained on?"
uv run kdb ask "Compare OpenVLA and Octo on LIBERO-Long." --show
uv run kdb ask "What success rate does GPT-4 reach on CALVIN?"     # should refuse
uv run kdb ask "What does pi0 achieve on LIBERO?" --save
uv run kdb history
```

### 6. Submission 1

```bash
uv run kdb status                        # WRITE DOWN the snapshot number: Submission 1's snapshot
uv run kdb export "<your shared Drive folder>"
uv run okf-restore "<your shared Drive folder>/<team>-<snapshot>" restored   # verify the export
```

Commit and push `project/` (code, `kdb.toml`, `kdb/` with ontology, papers and annotated PDFs, and
`ontology-ext/`), then submit the repo link as the course site describes. No row cites LIBERO-Plus: `kdb ingest` refuses it without `--held-out`.

### 7. Submission 2

```bash
uv run kdb ingest kdb/papers/2510.13626.pdf --held-out
uv run okf-validate kdb && uv run okf-ground kdb
uv run python scripts/findings.py <Submission 1 snapshot> --git <Submission 1 kdb commit>
uv run kdb export "<your shared Drive folder>"
```

`findings_draft.md` lists every row the ingest added or changed with its action, every contested row
with both sources, and the kDB pages that changed. Edit it into the two-page findings report.

## How it works

**Reading a paper** (`paper.py`). Each page becomes numbered segments, `[6.14] text`, built from
pdfplumber words with their boxes. A line that breaks at the column gutter is cut there, so on
two-column pages the left column is read before the right one, and two tables printed side by side
become separate segments. Wide gaps inside a segment are shown as ` | ` so table cells are visible.
Reference pages are skipped.

**Extraction** (`ingest.py`). A few pages per call, the agent returns typed facts: models,
datasets (with collection terms), trained_on links (with a role term), results (segment id + number
+ conditions), and new ontology terms. The output validator checks every quote with
`kdb_tools.locate.find_quote` (the matcher okf-ground uses) and every number inside the segment
the model named. Failures go back to the model with the reason; whatever still fails after the last
retry is dropped, never written.

**Context safety** (`llm.py`). Every prompt's size is estimated before sending and refused when it
does not fit; then the server's reported prompt tokens are compared with the estimate, and a large
gap (a silently cut prompt) is an error. A chunk that does not fit is re-read one page at a time.
Requests are paced (`min_interval`) and 429s are retried with backoff.

**Writing rows** (`ingest.Writer`). Names are resolved: "Ours" becomes the model the paper
presents, and a name the lake already has links to that row, so each entity has one row. A model
seen only in a results table gets its own row, with the name cell as evidence. Conditions are
mapped to Term IRIs by pref/alt label; an unknown benchmark, suite, task, robot or perturbation is
added to the team ontology `robotics-ext` (which extends `robotics`) through the SeedOntology
action, defined by a quote from the paper. Every quote and value is highlighted per line in
`kdb/annotated/<arxiv-id>.pdf`, the copy is registered with `RegisterMedia(annotates=...)`, and rows
go in with `UpsertObjects` after a dry run (rows the dry run refuses are dropped and reported).
Row IRIs are derived (results from paper, page and the value's position), so a re-ingest updates
rather than duplicates.

**Contradictions.** When a new result has the same model, task, benchmark, suite, embodiment,
perturbation and metric as a result from another paper but a different number, both rows stay and a
`contested` row names the older claim and the new evidence (`<row>#evidence/<i>`).

**Asking** (`ask.py`). Read-only tools: `find_entities`, `search_results` (by model and by term,
including narrower terms), `search_trained_on`, `contested_claims`, `get_evidence` (quotes only on
request), `list_terms`, and a read-only `sql`. Results are capped and say what was left out. The
output validator rejects a claim whose row or evidence index does not exist. `answerable=false` is a
refusal.

## Reading papers longer than the context window (stretch write-up)

The agent never sends a whole paper. It sends `pages_per_chunk` pages at a time (3 by default, about
6-10k tokens), estimates the size before each call and re-reads a chunk page by page when it does not
fit. Facts from different chunks are merged in code, not by the model: entity names are resolved
against the lake's registry, which every prompt lists, so a model named on page 2 and in a table on
page 9 lands on one row. The model never needs to see rows it cannot fit: contradictions are found in
code by comparing a new result's conditions with every stored result, so the check covers all rows
regardless of context size, and the older claim is kept with a `contested` row rather than
overwritten.
