"""Deterministic generation of carriers, clients, and broker accounts."""
from __future__ import annotations

from datetime import date, datetime

from broker_retrieval_bench.config import Config
from broker_retrieval_bench.models import (
    BrokerAccount, Carrier, ClientCompany, CRMRecord, EmailMessage,
    EmailThread, Policy, Workspace,
)
from broker_retrieval_bench.rng import make_rng

# E&O / Professional Liability is the target line; others are distractors.
LINES = [
    "E&O", "General Liability", "Cyber Liability",
    "Property", "Management Liability",
]

_INDUSTRIES = [
    ("Software", "SaaS platform", 8_000_000, 60),
    ("Consulting", "Management consulting", 3_500_000, 25),
    ("Architecture", "Architectural services", 2_000_000, 15),
    ("Insurance Brokerage", "Wholesale brokerage", 6_000_000, 40),
    ("Marketing", "Digital marketing agency", 1_500_000, 18),
]

_CARRIERS = [
    ("harbor_mutual", "Harbor Mutual Insurance", "standard",
     "Likes white-collar services under $25M revenue.", ["revenue", "employee_count"], ["questionnaire", "loss_run"]),
    ("novasys_specialty", "Novasys Specialty", "wholesale",
     "Non-standard E&O for tech and consulting.", ["revenue", "services_list"], ["questionnaire", "loss_run", "registry_extract"]),
    ("meridian_lloyd", "Meridian Lloyd's", "wholesale",
     "London market E&O with retroactive needs.", ["revenue", "retroactive_date"], ["questionnaire", "loss_run"]),
    ("anchor_underwriters", "Anchor Underwriters", "standard",
     "General Liability and Property focus; limited E&O appetite.", ["revenue"], ["questionnaire"]),
]

_FIRST = ["Nova", "Atlas", "Pinnacle", "Crest", "Vertex", "Summit", "Bright", "Keystone",
          "Northwind", "Lakeside", "Riverstone", "Greystone", "Solace", "Beacon", "Cobalt"]
_SUFFIX = ["Systems", "Consulting", "Partners", "Group", "Advisory", "Studios", "Labs", "Associates"]


def _slug(name: str) -> str:
    return name.lower().replace(" ", "_").replace(".", "")


class EntityFactory:
    @staticmethod
    def create(config: Config) -> Workspace:
        rng = make_rng(config.random_seed)
        ws = Workspace(config=config)

        ws.carriers = [
            Carrier(
                carrier_id=f"carrier_{cid}",
                name=name,
                market_type=mtype,
                appetite_notes=appetite,
                required_fields=fields,
                required_documents=docs,
                sensitive_activity_rules=["declined: cannabis", "declined: gambling"],
            )
            for (cid, name, mtype, appetite, fields, docs) in _CARRIERS
        ]
        carrier_ids = [c.carrier_id for c in ws.carriers]

        for i in range(config.nb_customers):
            legal = f"{rng.choice(_FIRST)} {rng.choice(_SUFFIX)}"
            slug = _slug(legal)
            client_id = f"client_{slug}_{i:03d}"
            industry, activity, base_rev, base_emp = rng.choice(_INDUSTRIES)
            country = rng.choice(["US", "UK"])
            jurisdiction = "US-DE" if country == "US" else "UK"
            company_number = f"{rng.randint(1000000, 9999999)}"
            # Some clients have an actual activity that differs from declared (noise signal).
            declared = activity
            actual = activity if rng.random() > 0.15 else f"{activity} (with dev/tools)"
            revenue = int(base_rev * rng.uniform(0.5, 1.8))
            employees = int(base_emp * rng.uniform(0.5, 1.6))

            ws.clients.append(ClientCompany(
                client_id=client_id, legal_name=f"{legal} {'Inc' if country == 'US' else 'Ltd'}",
                trading_name=legal, company_number=company_number, jurisdiction=jurisdiction,
                industry=industry, declared_activity=declared, actual_activity=actual,
                annual_revenue=revenue, employee_count=employees, country=country,
            ))

            renewal_year = rng.choice([2025, 2026, 2027])
            # Always include E&O for ~70% of accounts (target line), plus distractor lines.
            n_lines = rng.randint(1, 3)
            lines = list(rng.sample([l for l in LINES if l != "E&O"], n_lines))
            if rng.random() < 0.7 and "E&O" not in lines:
                lines.insert(0, "E&O")
            if not lines:
                lines = ["General Liability"]
            current = rng.choice(carrier_ids)
            targets = rng.sample([c for c in carrier_ids if c != current], k=min(2, len(carrier_ids) - 1))

            ws.accounts.append(BrokerAccount(
                account_id=f"acct_{slug}_{i:03d}_{renewal_year}",
                client_id=client_id, assigned_broker=rng.choice(["J. Patel", "R. Cole", "S. Nguyen"]),
                renewal_year=renewal_year, active_lines=lines, current_carrier=current,
                target_carriers=targets, crm_status=rng.choice(["active", "active", "renewing", "lapsed"]),
                internal_notes="",
            ))

        # --- Policies (current + prior year) per active line ---
        client_by_id = {c.client_id: c for c in ws.clients}
        for acct in ws.accounts:
            client = client_by_id[acct.client_id]
            for line in acct.active_lines:
                for year_offset, label in ((0, "current"), (-1, "prior")):
                    eff_year = acct.renewal_year + year_offset
                    pol_id = f"pol_{acct.client_id}_{line}_{eff_year}".replace(" ", "_").replace("&", "and").lower()
                    ws.policies.append(Policy(
                        policy_id=pol_id, client_id=acct.client_id, carrier_id=acct.current_carrier,
                        product=line, effective_date=date(eff_year, 1, 1), expiry_date=date(eff_year, 12, 31),
                        limits={"each_claim": rng.choice([1_000_000, 2_000_000, 5_000_000]),
                                "aggregate": rng.choice([2_000_000, 4_000_000, 10_000_000])},
                        deductible=rng.choice([5_000, 10_000, 25_000]),
                        retroactive_date=date(eff_year - 2, 1, 1) if line in ("E&O", "Management Liability") else None,
                        is_current_version=(label == "current"), version_label=label,
                    ))

        # --- CRM records ---
        for acct in ws.accounts:
            client = client_by_id[acct.client_id]
            ws.crm_records.append(CRMRecord(
                crm_record_id=f"crm_{acct.account_id}", client_id=acct.client_id, account_id=acct.account_id,
                revenue=client.annual_revenue, employee_count=client.employee_count,
                declared_activity=client.declared_activity,
                renewal_date=date(acct.renewal_year, 12, 31),
                last_contact_date=date(acct.renewal_year - 1, rng.randint(1, 12), rng.randint(1, 28)),
                notes="", source_freshness="fresh",
            ))

        # --- Email threads (renewal kickoff) ---
        for acct in ws.accounts:
            client = client_by_id[acct.client_id]
            created = datetime(acct.renewal_year - 1, rng.randint(1, 12), rng.randint(1, 28), 10, 0)
            ws.email_threads.append(EmailThread(
                thread_id=f"thread_{acct.account_id}", client_id=acct.client_id, account_id=acct.account_id,
                subject=f"{acct.renewal_year} renewal — {client.legal_name} ({', '.join(acct.active_lines)})",
                participants=[acct.assigned_broker, "underwriting@" + acct.current_carrier.replace("carrier_", "") + ".example.com"],
                messages=[EmailMessage(
                    message_id=f"msg_{acct.account_id}_1",
                    **{"from": acct.assigned_broker.lower().replace(" ", ".") + "@broker.example.com"},
                    to=["underwriting@example.com"], date=created,
                    body=f"Hi, kicking off the {acct.renewal_year} renewal for {client.legal_name}. "
                         f"Please advise on requirements for {', '.join(acct.active_lines)}.",
                )],
                attachment_document_ids=[], created_at=created, updated_at=created,
            ))

        return ws
