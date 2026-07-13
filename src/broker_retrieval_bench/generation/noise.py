"""Decides which artifacts get noise: stale versions, duplicates, misnamed files,
missing loss history, contradictory revenue, distractors, wrong-entity docs."""
from __future__ import annotations

from broker_retrieval_bench.models import (
    Document, DocumentFormat, DocumentType, SourceSystem, Workspace,
)
from broker_retrieval_bench.paths import client_folder, source_dir
from broker_retrieval_bench.rng import make_rng


class NoisePlanner:
    @staticmethod
    def plan(ws: Workspace) -> Workspace:
        ws = ws.model_copy(deep=True)
        rng = make_rng(ws.config.random_seed + 1)
        docs: list[Document] = []
        created_req_paths: set[str] = set()

        # index prior policies by client+product for stale-version pairing
        for acct in ws.accounts:
            client = next(c for c in ws.clients if c.client_id == acct.client_id)
            cfolder = client_folder(acct.client_id)

            for line in acct.active_lines:
                policies = [p for p in ws.policies if p.client_id == acct.client_id and p.product == line]
                current = next((p for p in policies if p.is_current_version), policies[-1])
                prior = next((p for p in policies if not p.is_current_version), None)

                # --- Current policy on Drive (PDF) ---
                docs.append(_doc(
                    f"doc_policy_{current.policy_id}_current", SourceSystem.DRIVE,
                    f"{cfolder}/policies/{_fn(current.product)}_policy_{current.effective_date.year}_current.pdf",
                    DocumentFormat.PDF, DocumentType.POLICY, client.client_id, acct.account_id,
                    current.carrier_id, current.policy_id, version_id=f"v{current.effective_date.year}_current",
                    effective=current.effective_date, expiry=current.expiry_date, is_current=True,
                    summary=f"Current {line} policy for {current.effective_date.year} renewal.",
                ))

                # --- Stale prior policy, sometimes MISNAMED as "final" ---
                if prior is not None:
                    misnamed = rng.random() < 0.4
                    fname = f"final_{_fn(line)}_policy_{prior.effective_date.year}.pdf" if misnamed else (
                        f"{_fn(line)}_policy_{prior.effective_date.year}_old.pdf")
                    docs.append(_doc(
                        f"doc_policy_{prior.policy_id}_stale", SourceSystem.DRIVE,
                        f"{cfolder}/policies/{fname}", DocumentFormat.PDF, DocumentType.POLICY,
                        client.client_id, acct.account_id, prior.carrier_id, prior.policy_id,
                        version_id=f"v{prior.effective_date.year}_stale", is_current=False,
                        noise_tags=(["stale_version"] + (["misnamed"] if misnamed else [])),
                        summary=f"Old {line} policy for {prior.effective_date.year}.",
                    ))

                # --- Loss run: present normally, sometimes MISSING (tagged on the client via a placeholder note doc) ---
                if rng.random() < 0.7:
                    docs.append(_doc(
                        f"doc_lossrun_{acct.account_id}_{line}", SourceSystem.DRIVE,
                        f"{cfolder}/loss_runs/loss_run_{_fn(line)}_{current.effective_date.year}.pdf",
                        DocumentFormat.PDF, DocumentType.LOSS_RUN, client.client_id, acct.account_id,
                        current.carrier_id, current.policy_id, summary=f"5-year loss run for {line}.",
                    ))
                else:
                    docs.append(_doc(
                        f"doc_lossrun_missing_{acct.account_id}_{line}", SourceSystem.CRM,
                        f"{source_dir(SourceSystem.CRM)}/records/{acct.account_id}_missing_lossrun_{_fn(line)}.md",
                        DocumentFormat.MD, DocumentType.NOTE, client.client_id, acct.account_id,
                        noise_tags=["missing_loss_history"],
                        summary=f"CRM note: loss run for {line} not yet received.",
                    ))

                # --- Questionnaire (DOCX) ---
                docs.append(_doc(
                    f"doc_questionnaire_{acct.account_id}_{line}", SourceSystem.DRIVE,
                    f"{cfolder}/questionnaires/{_fn(line)}_questionnaire_{current.effective_date.year}.docx",
                    DocumentFormat.DOCX, DocumentType.QUESTIONNAIRE, client.client_id, acct.account_id,
                    current.carrier_id, current.policy_id, summary=f"Completed {line} renewal questionnaire.",
                ))

                # --- Distractor: similar line policy for a different carrier (wrong entity / distractor) ---
                if rng.random() < 0.25 and len(ws.carriers) > 1:
                    other_carrier = rng.choice([c for c in ws.carriers if c.carrier_id != current.carrier_id])
                    docs.append(_doc(
                        f"doc_distractor_{acct.account_id}_{line}_{other_carrier.carrier_id}",
                        SourceSystem.DRIVE, f"{cfolder}/archive/{_fn(line)}_quote_{other_carrier.carrier_id}.pdf",
                        DocumentFormat.PDF, DocumentType.POLICY, client.client_id, acct.account_id,
                        other_carrier.carrier_id, is_distractor=True, noise_tags=["distractor"],
                        summary=f"Declined {line} quote from {other_carrier.name}.",
                    ))

            # --- CRM record (YAML) + export (XLSX), with optional stale/contradictory revenue ---
            crm = next(r for r in ws.crm_records if r.account_id == acct.account_id)
            contradict = rng.random() < 0.3
            if contradict:
                crm.revenue = int(client.annual_revenue * rng.uniform(0.4, 0.9))
                crm.source_freshness = "stale"
            docs.append(_doc(
                f"doc_crm_{acct.account_id}", SourceSystem.CRM,
                f"{source_dir(SourceSystem.CRM)}/records/{acct.account_id}.yaml",
                DocumentFormat.YAML, DocumentType.CRM_RECORD, client.client_id, acct.account_id,
                noise_tags=(["contradictory_revenue"] if contradict else []),
                summary="CRM account record" + (" (stale revenue)" if contradict else "") + ".",
                payload=crm.model_dump(mode="json"),
            ))
            export_is_xlsx = rng.random() < 0.5
            export_ext = "xlsx" if export_is_xlsx else "csv"
            docs.append(_doc(
                f"doc_crm_export_{acct.account_id}", SourceSystem.CRM,
                f"{source_dir(SourceSystem.CRM)}/exports/{acct.account_id}_export.{export_ext}",
                DocumentFormat.XLSX if export_is_xlsx else DocumentFormat.CSV,
                DocumentType.CRM_EXPORT, client.client_id, acct.account_id,
                noise_tags=(["contradictory_revenue"] if contradict else []),
                summary="CRM portfolio export row.",
                payload={"rows": [crm.model_dump(mode="json")]},
            ))

            # --- Registry extract (PDF): parent vs subsidiary noise ---
            parent = rng.random() < 0.3
            regname = "parent_company_extract.pdf" if parent else "company_extract.pdf"
            docs.append(_doc(
                f"doc_registry_{acct.account_id}", SourceSystem.REGISTRY,
                f"{source_dir(SourceSystem.REGISTRY)}/company_extracts/{acct.client_id}_{regname}",
                DocumentFormat.PDF, DocumentType.REGISTRY_EXTRACT, client.client_id, acct.account_id,
                noise_tags=(["wrong_entity"] if parent else []),
                summary=("Parent company registry extract (insured is a subsidiary)."
                         if parent else "Company registry extract."),
            ))

            # --- Carrier requirements (MD): generic vs current-carrier specific, sometimes outdated ---
            # Requirements are per-carrier (or one shared generic doc); many accounts legitimately share
            # the same file. Emit each distinct path ONCE to avoid render-time overwrites and redundant
            # generation. The rng.random() draw still happens every account so the RNG stream — and thus
            # determinism — is unchanged.
            generic = rng.random() < 0.3
            req_path = (
                f"{source_dir(SourceSystem.CARRIER_PORTAL)}/requirements/"
                f"{'generic_eo_requirements.md' if generic else current.carrier_id + '_eo_requirements.md'}"
            )
            if req_path not in created_req_paths:
                created_req_paths.add(req_path)
                docs.append(_doc(
                    f"doc_carrier_req_{'generic' if generic else current.carrier_id}",
                    SourceSystem.CARRIER_PORTAL, req_path,
                    DocumentFormat.MD, DocumentType.CARRIER_REQUIREMENTS, client.client_id, acct.account_id,
                    current.carrier_id, noise_tags=(["outdated_requirements"] if generic else []),
                    summary=("Generic (not carrier-specific) E&O requirements." if generic
                             else f"{current.carrier_id} E&O submission requirements."),
                ))

            # --- Email thread doc (MD) + duplicate attachment of the current policy in Gmail ---
            thread = next((t for t in ws.email_threads if t.account_id == acct.account_id), None)
            current_doc_id = f"doc_policy_{current.policy_id}_current"
            if thread is not None:
                docs.append(_doc(
                    f"doc_email_{thread.thread_id}", SourceSystem.GMAIL,
                    f"{source_dir(SourceSystem.GMAIL)}/threads/{thread.thread_id}.eml",
                    DocumentFormat.EML, DocumentType.EMAIL_THREAD, client.client_id, acct.account_id,
                    created=thread.created_at, summary=f"Renewal thread: {thread.subject}.",
                ))
                if rng.random() < 0.5:
                    dup_id = f"doc_email_{thread.thread_id}_attach_dup"
                    docs.append(_doc(
                        dup_id, SourceSystem.GMAIL,
                        f"{source_dir(SourceSystem.GMAIL)}/attachments/{current.policy_id}_copy.pdf",
                        DocumentFormat.PDF, DocumentType.POLICY, client.client_id, acct.account_id,
                        current.carrier_id, current.policy_id, is_duplicate_of=current_doc_id,
                        noise_tags=["duplicate"], summary="Duplicate of Drive current policy, emailed.",
                    ))
                    thread.attachment_document_ids.append(dup_id)

        ws.documents = docs
        return ws


def _doc(document_id, source, path, fmt, dtype, client_id, account_id,
         carrier_id=None, policy_id=None, version_id=None, is_current=True,
         effective=None, expiry=None, created=None, is_duplicate_of=None,
         is_distractor=False, noise_tags=None, summary="", payload=None) -> Document:
    return Document(
        document_id=document_id, source_system=source, path=path, format=fmt,
        document_type=dtype, client_id=client_id, account_id=account_id,
        carrier_id=carrier_id, policy_id=policy_id, version_id=version_id,
        is_current_version=is_current, effective_date=effective, expiry_date=expiry,
        created_at=created, is_duplicate_of=is_duplicate_of, is_distractor=is_distractor,
        noise_tags=noise_tags or [], content_summary=summary, payload=payload,
    )


def _fn(line: str) -> str:
    return line.replace(" ", "_").replace("&", "and").lower()
