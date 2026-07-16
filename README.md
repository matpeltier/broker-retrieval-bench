# broker-retrieval-bench

`broker-retrieval-bench` is a synthetic brokerage information-system generator and retrieval benchmark. It generates a realistic synthetic brokerage workspace (insurance documents, manifests, gold retrieval tasks), then evaluates multiple retrieval strategies (BM25, vector embeddings via FAISS, and hybrid BM25+vector via Reciprocal Rank Fusion) against the gold tasks. It also includes a workflow-evaluation pipeline (Spec 4) that runs LLM-based generation and judging on retrieved context. The benchmark produces metrics (recall, MRR, nDCG, forbidden/wrong-version/stale/noise tracking) and comparison reports across strategies.

## Install

```bash
git clone <repo>
cd broker-retrieval-bench
python -m venv .venv
.venv/bin/pip install -e ".[dev]"
cp .env.example .env
# edit .env to add your OPENROUTER_API_KEY and BROKER_SEED_TEXT_MODEL
```

## Environment variables

Create a `.env` file (auto-loaded at CLI startup via python-dotenv). Copy `.env.example` as a template.

### Required

| Variable | Used by | Description |
|---|---|---|
| `OPENROUTER_API_KEY` | seed, index --strategy vector/hybrid, retrieve/eval --strategy vector/hybrid, workflow | OpenRouter API key |
| `BROKER_SEED_TEXT_MODEL` | seed | Model slug for text/JSON content generation |

### Strategy-specific

| Variable | Used by | Description |
|---|---|---|
| `BROKER_EMBEDDING_MODEL` | index/retrieve/eval --strategy vector\|hybrid | Model slug for embeddings |
| `BROKER_EVAL_MODEL` | workflow | Model being evaluated |
| `BROKER_JUDGE_MODEL` | workflow | Model that proposes judge scores |

### Optional (with defaults)

| Variable | Default | Description |
|---|---|---|
| `OPENROUTER_BASE_URL` | `https://openrouter.ai/api/v1` | OpenRouter base URL |
| `EMBEDDING_BATCH_SIZE` | `32` | Docs per embedding request |
| `EMBEDDING_CONCURRENCY` | `3` | Parallel embedding requests |
| `HYBRID_RRF_K` | `60` | RRF constant |
| `HYBRID_BM25_CANDIDATES` | `50` | Top-N BM25 candidates for fusion |
| `HYBRID_VECTOR_CANDIDATES` | `50` | Top-N vector candidates for fusion |
| `NB_CUSTOMERS` | `100` | Synthetic client companies |
| `NB_FILES_PER_CUSTOMER` | `10` | Avg files per customer |
| `NB_RETRIEVAL_TASKS` | `50` | Gold retrieval tasks |
| `RANDOM_SEED` | `42` | Deterministic generation |
| `GEN_CONCURRENCY` | `5` | Parallel OpenRouter requests |

## Output directory structure

```
synthetic_workspace/          # generated insurance documents
manifests/                    # workspace manifest + generation report
  workspace_manifest.yaml
gold/                        # gold retrieval tasks + generation report
  retrieval_tasks.yaml
indexes/
  sqlite/broker_workspace.db # BM25 FTS5 index
  faiss/                     # FAISS vector index (index, embeddings, mapping, metadata)
runs/
  retrieval/<timestamp>/   # per-run evaluation outputs
    config.yaml
    results.jsonl
    metrics.json
    report.md
  retrieval_comparisons/<timestamp>/
    comparison.json
    comparison.md
    task_deltas.csv
```

`.env`, `synthetic_workspace/`, `manifests/`, `gold/`, `indexes/`, `runs/` are gitignored — they contain generated/runtime data, not source code.

## CLI commands

All commands are available via `broker-retrieval-bench` or `python -m broker_retrieval_bench.cli`.

```
Commands:
  compare-retrieval  Compare multiple retrieval runs and write a comparison report.
  eval-retrieval     Evaluate retrieval for all gold tasks and write a run report.
  index              Build the search index from the canonical workspace.
  judge-workflow     Generate judge suggestions for a workflow run.
  report-workflow    Aggregate reviewed scores into metrics and reports.
  retrieve           Run retrieval for a single task and print ranked results.
  review-workflow    Create or update a human-reviewable scores file.
  run-workflow       Build context packages from a retrieval run and generate answers.
  seed               Generate the canonical synthetic workspace.
```

### seed

```
broker-retrieval-bench seed [--force]
```

Generates `synthetic_workspace/` (insurance documents), `manifests/workspace_manifest.yaml`, and `gold/retrieval_tasks.yaml`. Calls OpenRouter to generate realistic document text. Requires `OPENROUTER_API_KEY` and `BROKER_SEED_TEXT_MODEL`. Use `--force` to regenerate (deletes existing workspace first).

### index

```
broker-retrieval-bench index [--force] [--strategy bm25|vector|hybrid]
```

Builds the search index. Default strategy: `bm25`.

- `bm25` → `indexes/sqlite/broker_workspace.db` (SQLite FTS5)
- `vector` → `indexes/faiss/` (FAISS index + embeddings store; requires `BROKER_EMBEDDING_MODEL`)
- `hybrid` → builds both bm25 and vector indexes

Use `--force` to delete and rebuild. Vector/hybrid require `OPENROUTER_API_KEY` + `BROKER_EMBEDDING_MODEL`.

### retrieve

```
broker-retrieval-bench retrieve --task-id <id> [--top-k 10] [--strategy bm25|vector|hybrid]
```

Runs retrieval for a single gold task and prints a ranked results table. Default strategy: `bm25`, default top-k: 10. Vector/hybrid require `BROKER_EMBEDDING_MODEL`.

### eval-retrieval

```
broker-retrieval-bench eval-retrieval [--top-k 10] [--strategy bm25|vector|hybrid]
```

Evaluates retrieval across all gold tasks. Writes `runs/retrieval/<timestamp>/{config.yaml, results.jsonl, metrics.json, report.md}`. Default strategy: `bm25`. Vector/hybrid require `BROKER_EMBEDDING_MODEL`.

### compare-retrieval

```
broker-retrieval-bench compare-retrieval --runs <run_dir1> --runs <run_dir2> [--runs <run_dir3> ...]
```

Compares two or more retrieval runs. Writes `runs/retrieval_comparisons/<timestamp>/{comparison.json, comparison.md, task_deltas.csv}`. The `--runs` flag must be repeated for each run directory (Click `multiple=True`). The report includes: metric table by strategy, deltas vs bm25 baseline, improved/degraded tasks, stale-version vs wrong-entity breakdown, family + line-of-business breakdowns.

### Workflow (Spec 4) commands

Optional workflow commands for LLM generation and judging on retrieved context:

- `run-workflow --retrieval-run <dir> [--top-k N]` — builds context packages from a retrieval run and generates LLM answers.
- `judge-workflow --run <dir> [--model MODEL]` — generates judge scores.
- `review-workflow` — creates a human-reviewable scores file.
- `report-workflow --run <dir>` — aggregates reviewed scores into metrics.

## Retrieval strategies

- **BM25** (`bm25`): SQLite FTS5 with Porter tokenizer. Metadata-filtered (client_id, account_id, line_of_business). Query tokens OR-joined for recall then ranked by BM25 relevance.
- **Vector** (`vector`): OpenRouter embeddings (one per document) + FAISS IndexFlatIP (cosine similarity on L2-normalized vectors). Same metadata filtering. Query embedded via the same model on search.
- **Hybrid** (`hybrid`): Reciprocal Rank Fusion combining BM25 top-N and vector top-N. `score(doc) = sum 1/(k + rank_i)`. Each result carries per-strategy ranks + scores.

## Evaluation metrics

Each `eval-retrieval` run produces:

| Metric | Description |
|---|---|
| recall_at_5 / recall_at_10 | Fraction of required docs in top-5/10 |
| mrr_at_10 | Mean reciprocal rank of first required doc |
| ndcg_at_10 | Normalized DCG (gains: required=3, supporting=1, distractor=0, forbidden=0) |
| forbidden_at_10_rate | Fraction of tasks with a forbidden doc in top-10 |
| wrong_version_at_1/3/5/10_rate | Fraction of tasks with a stale/wrong-version doc in top-N |
| wrong_entity_at_1/3/5/10_rate | Fraction of tasks with a wrong-entity doc in top-N |
| average_stale_documents_in_top_10 | Avg count of stale docs in top-10 |
| average_wrong_entity_documents_in_top_10 | Avg count of wrong-entity docs in top-10 |
| noise_at_10_rate | Avg fraction of distractor/forbidden in top-10 |

Breakdowns by task family and line of business are included.

## Task families

- `submission_context_assembly` — assemble submission package docs
- `missing_document_check` — identify which required document is missing
- `current_version_retrieval` — retrieve current policy + loss run for a line of business
- `entity_disambiguation` — disambiguate between same-name/different-entity accounts

## Full pipeline (end-to-end)

```bash
# 1. Generate the synthetic workspace + manifest + gold tasks
broker-retrieval-bench seed [--force]

# 2. Build indexes (repeat per strategy)
broker-retrieval-bench index --strategy bm25 --force
broker-retrieval-bench index --strategy vector --force   # needs BROKER_EMBEDDING_MODEL
broker-retrieval-bench index --strategy hybrid --force    # builds both

# 3. Evaluate each strategy
broker-retrieval-bench eval-retrieval --strategy bm25 --top-k 10
broker-retrieval-bench eval-retrieval --strategy vector --top-k 10
broker-retrieval-bench eval-retrieval --strategy hybrid --top-k 10

# 4. Compare the runs (repeat --runs for each)
broker-retrieval-bench compare-retrieval \
  --runs runs/retrieval/<ts_bm25> \
  --runs runs/retrieval/<ts_vector> \
  --runs runs/retrieval/<ts_hybrid>

# 5. View results
cat runs/retrieval_comparisons/<ts>/comparison.md
```

## Testing

```bash
.venv/bin/python -m pytest
```

Note: running tests dirties binary fixtures (`tests/fixtures/text/sample.{docx,pdf,xlsx}`). Restore with:

```bash
git checkout -- tests/fixtures/text/
```

## Tech

- Python ≥ 3.11
- pydantic, click, httpx, PyYAML
- SQLite FTS5 (Porter tokenizer)
- FAISS (faiss-cpu) + numpy for vector retrieval
- OpenRouter API for embeddings + generation + judging
- python-dotenv for auto-loading `.env`
- reportlab, python-docx, openpyxl, pypdf for document rendering/extraction
