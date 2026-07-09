# Synthetic Brokerage Workspace V1 Design

## Goal

Build a synthetic brokerage information system that can later support retrieval benchmarks for Professional Liability / E&O submission preparation.

The immediate goal is not to build the retriever, model runner, evaluation layer, or MCP server. V1 only generates a realistic, messy, multi-source workspace that looks closer to how a small brokerage stores client and policy information.

This workspace supports Article 3:

> The model can read the file, but the broker still has to find it.

## Product Decision

V1 focuses on synthetic information-system generation, not retrieval.

Article 2 tested a baseline where the broker manually gave the assistant the right files. That was useful, but it skipped the upstream operational work: finding those files. Article 3 needs a dataset that exposes that hidden work.

The generated workspace should contain the same kinds of mess a broker faces:

- client information spread across systems;
- old and current policy versions;
- attachments duplicated between email and drive;
- CRM exports with partial or stale values;
- loss runs that may be missing or outdated;
- carrier requirements in separate locations;
- documents with misleading names;
- multiple legal entities that can be confused.

If the synthetic workspace is too clean, the retrieval benchmark will not teach us much.

## Scope

### In Scope

- A standalone repository at `src/broker-retrieval-bench`.
- A single CLI command: `broker-retrieval-bench seed`.
- A staged, seed-driven synthetic data generator.
- A canonical generated workspace at `synthetic_workspace/`.
- A multi-source mocked information system with separate folders for Gmail, Drive, CRM, carrier portal, and registry data.
- Plausible US/UK brokerage data with E&O / Professional Liability as the target line and other insurance lines as distractors.
- Mixed real file formats: Markdown or EML, CSV, XLSX, DOCX, PDF, YAML/JSON.
- Intentional noise: stale versions, duplicates, misnamed files, wrong-entity documents, incomplete loss history, contradictory revenue, and outdated CRM values.
- A `workspace_manifest.yaml` that records all generated entities, documents, source systems, versions, paths, and relationships.
- A human-readable `generation_report.md`.

### Out Of Scope For V1

- Retrieval algorithms.
- Retrieval metrics.
- Model answer generation.
- MCP servers.
- Agent workflows.
- Full benchmark reports.
- Any write actions into mocked systems.
- Image generation, screenshots, OCR, and scanned PDFs.

## User Interface

The only user-facing command in V1 is:

```bash
broker-retrieval-bench seed
broker-retrieval-bench seed --force
```

Behavior:

- `seed` refuses to run if `synthetic_workspace/` or `manifests/workspace_manifest.yaml` already exists.
- `seed --force` regenerates the canonical workspace.
- The command creates one shared workspace, not per-run workspaces.
- Future benchmark runs will read this workspace without modifying it.

## Configuration

Configuration comes from environment variables. A seed config file may provide defaults, but environment variables override them.

Required:

```text
OPENROUTER_API_KEY
BROKER_SEED_TEXT_MODEL
```

Optional with defaults:

```text
NB_CUSTOMERS=100
NB_FILES_PER_CUSTOMER=10
RANDOM_SEED=42
GEN_CONCURRENCY=5
```

Semantics:

- `NB_CUSTOMERS` controls the portfolio size.
- `NB_FILES_PER_CUSTOMER` is a target average, not an exact value.
- `RANDOM_SEED` controls deterministic entity, relationship, and noise planning.
- `GEN_CONCURRENCY` caps concurrent OpenRouter calls.

## Repository Shape

```text
src/broker-retrieval-bench/
  README.md
  pyproject.toml

  docs/
    specs/
      synthetic-brokerage-workspace-v1.md

  seed/
    seed_config.yaml
    prompts/
      email_thread.md
      policy.md
      crm_note.md
      loss_run.md
      questionnaire.md
      carrier_requirements.md
      registry_extract.md

  synthetic_workspace/
    gmail/
      threads/
      attachments/
    drive/
      clients/
      shared/
      archive/
    crm/
      records/
      exports/
    carrier_portal/
      requirements/
      forms/
    registry/
      company_extracts/

  manifests/
    workspace_manifest.yaml
    generation_report.md

  src/
    broker_retrieval_bench/
      cli.py
      config.py
      models.py
      generation/
      rendering/
      workspace/
      manifests/

  tests/
```

The exact implementation files can evolve, but source folders, manifest paths, and the `seed` CLI contract should remain stable because later retrieval benchmarks will depend on them.

## Domain Shape

V1 simulates a small US/UK-focused insurance brokerage portfolio.

Defaults:

- `NB_CUSTOMERS=100`.
- `NB_FILES_PER_CUSTOMER=10`.
- Target total: roughly 800 to 1200 files, depending on noise and line mix.

Portfolio mix:

- E&O / Professional Liability is the target line for future retrieval tasks.
- The workspace also includes other lines to create realistic distractors:
  - General Liability;
  - Cyber Liability;
  - Property / Business Owner;
  - Management Liability / D&O.

The generator should not force exactly 10 files per client. Some clients will have fewer files, some more, depending on active lines, renewal year, email activity, duplicates, stale versions, missing documents, and carrier-specific materials.

Locale and terminology:

- English-language artifacts.
- Fictional US and UK companies.
- Terms such as `E&O`, `Professional Liability`, `General Liability`, `Cyber Liability`, and `Management Liability`.
- Dates are normalized in the manifest, even if document text uses US or UK formatting.

## Architecture

V1 uses a staged pipeline behind a simple CLI.

```text
broker-retrieval-bench seed --force
        ↓
ConfigLoader
        ↓
EntityFactory
        ↓
NoisePlanner
        ↓
ContentGenerator(OpenRouter)
        ↓
DocumentRenderer
        ↓
WorkspaceWriter
        ↓
ManifestBuilder + generation_report.md
```

Responsibilities:

- `ConfigLoader`: reads environment variables, validates required settings, and applies defaults.
- `EntityFactory`: creates deterministic clients, carriers, accounts, policies, and source objects.
- `NoisePlanner`: decides which clients/documents get stale versions, duplicates, misnamed files, missing loss history, and revenue contradictions.
- `ContentGenerator`: calls OpenRouter concurrently to generate realistic content for each artifact.
- `DocumentRenderer`: turns validated content into real files: PDF, DOCX, XLSX, CSV, MD/EML.
- `WorkspaceWriter`: writes files into source-specific folders.
- `ManifestBuilder`: writes `workspace_manifest.yaml` and `generation_report.md`.

Key principle:

- Python controls IDs, relationships, source placement, dates, versions, and noise labels.
- OpenRouter generates realistic content only inside those constraints.

## Core Entities

The synthetic workspace should be generated from explicit entities rather than ad hoc documents.

### ClientCompany

Represents the insured business.

Fields:

- `client_id`
- `legal_name`
- `trading_name`
- `company_number`
- `jurisdiction`
- `industry`
- `declared_activity`
- `actual_activity`
- `annual_revenue`
- `employee_count`
- `country`

### BrokerAccount

Represents the brokerage account context.

Fields:

- `account_id`
- `client_id`
- `assigned_broker`
- `renewal_year`
- `active_lines`
- `current_carrier`
- `target_carriers`
- `crm_status`
- `internal_notes`

### Carrier

Represents a fictional insurer or wholesaler.

Fields:

- `carrier_id`
- `name`
- `market_type`
- `appetite_notes`
- `required_fields`
- `required_documents`
- `sensitive_activity_rules`

### Policy

Represents current, prior, and stale policies.

Fields:

- `policy_id`
- `client_id`
- `carrier_id`
- `product`
- `effective_date`
- `expiry_date`
- `limits`
- `deductible`
- `retroactive_date`
- `is_current_version`
- `version_label`

### Document

Represents any generated artifact across systems.

Fields:

- `document_id`
- `source_system`
- `path`
- `format`
- `document_type`
- `client_id`
- `account_id`
- `carrier_id`
- `policy_id`
- `created_at`
- `effective_date`
- `expiry_date`
- `version_id`
- `is_current_version`
- `is_duplicate_of`
- `is_distractor`
- `noise_tags`
- `content_summary`

### EmailThread

Represents Gmail-like communication.

Fields:

- `thread_id`
- `client_id`
- `account_id`
- `subject`
- `participants`
- `messages`
- `attachment_document_ids`
- `created_at`
- `updated_at`

### CRMRecord

Represents structured client/account data.

Fields:

- `crm_record_id`
- `client_id`
- `account_id`
- `revenue`
- `employee_count`
- `declared_activity`
- `renewal_date`
- `last_contact_date`
- `notes`
- `source_freshness`

## Source Systems

### Gmail

Purpose: simulate client and carrier communication.

Artifacts:

- email threads as `.md` or `.eml`;
- attachments copied into `gmail/attachments`;
- thread metadata in manifest.

Noise examples:

- old renewal threads;
- attachments that are duplicates of drive documents;
- replies that mention updated revenue but do not attach a new questionnaire;
- carrier emails with partial requirements.

### Drive

Purpose: simulate shared folders and document storage.

Artifacts:

- client folders;
- shared templates;
- archive folders;
- current and stale policies;
- loss runs;
- questionnaires;
- company registry extracts.

Noise examples:

- `final_policy.pdf` that is not current;
- duplicate loss run in both Gmail and Drive;
- documents placed in archive but still easy to find by filename;
- similar company names in neighboring folders.

### CRM

Purpose: simulate structured business data.

Artifacts:

- per-account records as JSON or YAML;
- exported CSV/XLSX tables;
- notes fields with useful but imperfect context.

Noise examples:

- stale revenue;
- outdated activity;
- notes mentioning missing loss history;
- account status that conflicts with email.

### Carrier Portal

Purpose: simulate insurer/wholesaler requirements without screenshots in V1.

Artifacts:

- requirement documents;
- forms;
- carrier-specific checklists.

Noise examples:

- generic requirement file vs current carrier-specific requirement;
- outdated requirement file in archive;
- similar forms for different lines of insurance.

### Registry

Purpose: simulate company identity documents.

Artifacts:

- company registry extracts as PDF;
- legal entity summaries;
- parent/subsidiary variants.

Noise examples:

- parent company extract when the insured is a subsidiary;
- outdated registered address;
- similar legal names.

## Document Formats

V1 generates real files, not only Markdown placeholders.

Included formats:

- `.md` or `.eml` for email threads;
- `.csv` and `.xlsx` for CRM exports;
- `.docx` for questionnaires;
- `.pdf` for policies, loss runs, and registry extracts;
- `.md` or `.pdf` for carrier requirements;
- `.yaml` or `.json` for manifests and structured source metadata.

Excluded formats:

- `.png`;
- screenshots;
- scanned PDFs;
- OCR-only documents.

Renderers:

- `reportlab` for simple text-selectable PDFs;
- `python-docx` for DOCX;
- `openpyxl` for XLSX;
- Python standard library modules for CSV, JSON, Markdown/text, email-like files, and filesystem operations.

## OpenRouter Content Generation

OpenRouter is mandatory in V1.

Environment:

```text
OPENROUTER_API_KEY
BROKER_SEED_TEXT_MODEL
GEN_CONCURRENCY
```

Behavior:

- `ContentGenerator` calls OpenRouter concurrently with `GEN_CONCURRENCY`.
- The LLM generates artifact content, not workspace structure.
- Python owns IDs, dates, relationships, source placement, noise labels, and manifest truth.

Output format:

- Use strict JSON for structured artifacts:
  - policies;
  - questionnaires;
  - loss runs;
  - registry extracts;
  - carrier requirements.
- Use controlled Markdown/text for:
  - email bodies;
  - broker notes;
  - internal CRM notes.

Validation:

- JSON must validate against local Pydantic models.
- Required fields must be present.
- Generated content must not contradict the deterministic manifest unless `NoisePlanner` intentionally planned that contradiction.
- If generation fails after bounded retries, the whole seed command fails strictly.

No fallback templates:

- no silent degraded generation;
- no mixed "some LLM, some template" dataset.

## Atomicity And Failure Handling

Generation is LLM-dependent and potentially costly, so V1 must avoid silent partial workspaces.

Behavior:

- `broker-retrieval-bench seed` refuses to run if a workspace already exists.
- `broker-retrieval-bench seed --force` regenerates the workspace.
- Generation writes first to a staging folder such as `.tmp_workspace_generation/`.
- If all artifacts, manifest, and report are valid, the staging folder is promoted to canonical outputs:
  - `synthetic_workspace/`
  - `manifests/`
- If any artifact fails after retries:
  - generation stops;
  - the staging folder is deleted or marked failed;
  - the previous canonical workspace is not replaced;
  - the CLI prints a clear error.

Retries/timeouts:

- OpenRouter calls use bounded retries.
- Timeouts are explicit.
- Concurrent generation has a configurable cap via `GEN_CONCURRENCY`.

This makes `seed --force` safer: the old valid workspace should not be destroyed until the new one is complete.

## Manifest Requirements

The manifest is the source of truth for future retrieval tasks.

`manifests/workspace_manifest.yaml` must record:

- generation config:
  - `random_seed`;
  - `nb_customers`;
  - `nb_files_per_customer`;
  - `text_model`;
  - timestamps;
- all generated clients;
- all generated accounts;
- all generated carriers;
- all generated policies;
- all generated CRM records;
- all generated email threads;
- all generated documents;
- all email attachment relationships;
- all duplicate and duplicate-source relationships;
- all stale/current version relationships;
- all distractor documents;
- all noise tags;
- all source paths.

Example document entry:

```yaml
- document_id: doc_policy_novasys_2026_current
  source_system: drive
  path: synthetic_workspace/drive/clients/novasys/policies/eo_policy_2026_current.pdf
  format: pdf
  document_type: policy
  client_id: client_novasys
  account_id: acct_novasys_2026
  carrier_id: carrier_harbor_mutual
  policy_id: pol_novasys_2026
  version_id: v2026_current
  is_current_version: true
  is_duplicate_of: null
  is_distractor: false
  noise_tags: []
  content_summary: Current E&O policy for 2026 renewal.
```

## Generation Report

`manifests/generation_report.md` must be human-readable and useful for GitHub and Article 3.

It should include:

- number of clients;
- total files;
- files by source;
- files by format;
- clients by insurance line;
- stale versions count;
- duplicates count;
- misnamed files count;
- missing loss history count;
- contradictory revenue count;
- OpenRouter model used;
- random seed;
- generation duration;
- concurrency.

## Generation Flow

The generator follows a staged process:

```text
config
  ↓
generate carriers
  ↓
generate clients and broker accounts
  ↓
generate policies, CRM records, and carrier requirements
  ↓
plan source-specific artifacts
  ↓
inject noise
  ↓
generate artifact content with OpenRouter
  ↓
render files
  ↓
write staged workspace files
  ↓
validate files and manifest
  ↓
promote staged workspace
  ↓
write generation report
```

The LLM should not generate the whole workspace in one prompt. It generates realistic text for specific artifacts after deterministic code has already decided the facts, IDs, dates, relationships, and noise.

## Testing Requirements

V1 tests focus on generation integrity, not retrieval.

Core tests:

- config environment parsing works and fails clearly when required env vars are missing;
- `seed` refuses to overwrite an existing workspace;
- `seed --force` uses staging and promotes only on success;
- generated manifest schema is valid;
- every manifest document path exists;
- every generated file is represented in the manifest;
- every duplicate points to an existing original;
- every stale/current relationship is coherent;
- generated file counts are within an expected tolerance around `NB_CUSTOMERS * NB_FILES_PER_CUSTOMER`;
- sample PDF, DOCX, and XLSX files can be opened/read by test utilities.

Tests should mock OpenRouter calls where possible. Full generation with a real model can be treated as an integration run, not a normal unit test.

## V1 Success Criteria

V1 is successful when:

- one command generates a complete canonical workspace;
- generated files are separated by source system;
- generated files include multiple real formats;
- no images/OCR complexity exists in V1;
- OpenRouter content is validated before rendering;
- the workspace contains realistic noise;
- every generated document appears in the manifest;
- duplicates, stale versions, and distractors are explicitly labeled;
- generation is reproducible at the structure/manifest level for a fixed seed;
- `generation_report.md` gives a clear summary for GitHub and Article 3;
- the manifest is reliable enough to define retrieval tasks in the next phase.

## Non-Goals And Deferrals

The following should wait until the next phase:

- retrieval task labels;
- retrieval evaluation metrics;
- BM25 or vector indexes;
- model answer generation;
- MCP wrappers;
- write tools;
- image generation;
- screenshots;
- OCR or scanned PDFs;
- permission simulation beyond basic metadata fields.

## Article 3 Connection

This V1 supports the article by making the hidden cost visible.

The article can say:

> Before testing retrieval, I needed something closer to the real problem: not a clean folder of files, but a messy brokerage information system with emails, CRM exports, shared drive documents, stale versions, duplicates, and carrier requirements.

This gives the project a stronger foundation than testing RAG on a clean hand-picked folder.
