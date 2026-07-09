# Synthetic Brokerage Workspace V1 Design

## Goal

Build a synthetic brokerage information system that can later support retrieval benchmarks for Professional Liability / E&O submission preparation.

The immediate goal is not to build the retriever, model runner, or evaluation layer. The V1 goal is to generate a realistic, messy, multi-source workspace that looks closer to how a small brokerage actually stores client and policy information.

This workspace will support Article 3:

> The model can read the file, but the broker still has to find it.

## Scope

### In Scope

- A standalone repository at `src/broker-retrieval-bench`.
- A seed-driven synthetic data generator.
- A multi-source mocked information system with separate source folders.
- Plausible E&O / Professional Liability brokerage data.
- Mixed document formats: Markdown, CSV, XLSX, DOCX, PDF, PNG, YAML/JSON.
- Intentional noise: stale versions, duplicates, misnamed files, wrong-entity documents, incomplete loss history, and contradictory fields.
- A `workspace_manifest` that records all generated entities, documents, source systems, versions, and relationships.

### Out Of Scope For V1

- Retrieval algorithms.
- Retrieval metrics.
- Model API calls.
- MCP servers.
- Agent workflows.
- Full benchmark reports.
- Any write actions into mocked systems.

## Why This Comes Before Retrieval

Article 2 tested the baseline where the broker manually gave the assistant the right files. That was useful, but it skipped the upstream operational work: finding those files.

To test retrieval properly, we first need a workspace that contains the same kinds of mess a broker faces:

- client information spread across systems;
- old and current policy versions;
- attachments duplicated between email and drive;
- CRM exports with partial or stale values;
- loss runs that may be missing or outdated;
- carrier requirements in separate locations;
- documents with misleading names;
- multiple legal entities that can be confused.

If the synthetic workspace is too clean, the retrieval benchmark will not teach us much.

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
      policy_pdf.md
      crm_export.md
      loss_run.md
      questionnaire_docx.md
      carrier_requirements.md
      portal_screenshot.md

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
      screenshots/
    registry/
      company_extracts/

  manifests/
    workspace_manifest.yaml
    generation_report.md

  src/
    broker_retrieval_bench/
      seed/
      sources/
      documents/

  tests/
```

The exact implementation files can evolve, but source folders and manifest outputs should remain stable because later retrieval benchmarks will depend on them.

## Seed Configuration

The generator should be controlled by a seed config so the workspace can be reproduced and varied.

Example shape:

```yaml
workspace:
  random_seed: 42
  clients: 30
  carriers: 5
  years: [2024, 2025, 2026]
  products:
    - professional_liability
    - e_and_o

noise:
  stale_versions_rate: 0.25
  duplicate_documents_rate: 0.20
  misnamed_files_rate: 0.15
  wrong_entity_docs_rate: 0.10
  missing_loss_history_rate: 0.20
  contradictory_revenue_rate: 0.20
  outdated_crm_rate: 0.15

sources:
  gmail: true
  drive: true
  crm: true
  carrier_portal: true
  registry: true
```

V1 should support deterministic generation from `random_seed`.

## Core Entities

The synthetic workspace should be generated from explicit entities rather than ad hoc documents.

### ClientCompany

Represents the insured business.

Fields:

- `client_id`
- `legal_name`
- `trading_name`
- `company_number`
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
- `current_carrier`
- `target_carriers`
- `crm_status`
- `internal_notes`

### Carrier

Represents a fictional insurer or wholesaler.

Fields:

- `carrier_id`
- `name`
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

Purpose: simulate insurer/wholesaler requirements.

Artifacts:

- requirement documents;
- forms;
- screenshots;
- carrier-specific checklists.

Noise examples:

- generic requirement file vs current carrier-specific requirement;
- screenshot with missing fields;
- outdated requirement file in archive.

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

V1 should generate a practical mix of formats:

- `.md` for emails, notes, and lightweight requirements;
- `.csv` and `.xlsx` for CRM exports;
- `.docx` for questionnaires;
- `.pdf` for policies, loss runs, and registry extracts;
- `.png` for portal screenshots;
- `.yaml` or `.json` for manifests and structured source metadata.

The generator should produce real files, not only Markdown placeholders.

## Manifest Requirements

The manifest is the most important artifact in V1.

It must record:

- all generated clients;
- all generated accounts;
- all generated carriers;
- all generated policies;
- all generated documents;
- all email threads and attachment relationships;
- all duplicates and duplicate source relationships;
- all stale/current version relationships;
- all distractor documents;
- all noise tags;
- source paths.

Example document entry:

```yaml
- document_id: doc_policy_novasys_2026_current
  source_system: drive
  path: synthetic_workspace/drive/clients/novasys/policies/eo_policy_2026_current.pdf
  document_type: policy
  client_id: client_novasys
  account_id: acct_novasys_2026
  carrier_id: carrier_harbor_mutual
  policy_id: pol_novasys_2026
  is_current_version: true
  is_duplicate_of: null
  is_distractor: false
  noise_tags: []
```

## Generation Flow

The generator should follow a staged process:

```text
seed_config
  ↓
generate carriers
  ↓
generate clients and broker accounts
  ↓
generate policies, CRM records, and carrier requirements
  ↓
generate source-specific artifacts
  ↓
inject noise
  ↓
write workspace files
  ↓
write manifest and generation report
```

LLM generation can be used to create plausible text content, but the workspace structure and metadata should be controlled by deterministic code.

## LLM Use In Seeding

The LLM should not generate the whole workspace in one prompt.

Recommended pattern:

- deterministic code creates entities, IDs, relationships, dates, and noise decisions;
- the LLM generates realistic text for specific artifacts;
- generated text is validated before writing files;
- if LLM generation fails, deterministic fallback templates produce valid artifacts.

This keeps the workspace reproducible and prevents the manifest from drifting away from generated files.

## V1 Success Criteria

V1 is successful when:

- the repo can generate a synthetic workspace from a seed config;
- generated files are separated by source system;
- generated files include multiple real formats;
- the workspace contains realistic noise;
- every generated document appears in the manifest;
- duplicates, stale versions, and distractors are explicitly labeled;
- generation is deterministic for a fixed seed, except for optional LLM text content when explicitly enabled;
- the workspace is rich enough to define retrieval tasks later.

## Non-Goals And Deferrals

The following should wait until the next phase:

- retrieval task labels;
- retrieval evaluation metrics;
- BM25 or vector indexes;
- model answer generation;
- MCP wrappers;
- write tools;
- permission simulation beyond basic metadata fields.

## Article 3 Connection

This V1 supports the article by making the hidden cost visible.

The article can say:

> Before testing retrieval, I needed something closer to the real problem: not a clean folder of files, but a messy brokerage information system with emails, CRM exports, shared drive documents, stale versions, duplicates, and carrier requirements.

This gives the project a stronger foundation than testing RAG on a clean hand-picked folder.
