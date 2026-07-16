"""Select account/client candidates for gold task generation."""
from __future__ import annotations

from pydantic import BaseModel

from broker_retrieval_bench.gold.normalization import EO_SLUG, normalize_line_of_business
from broker_retrieval_bench.models import Workspace
from broker_retrieval_bench.rng import make_rng

NOISE_TAGS = {
    "stale_version",
    "duplicate",
    "wrong_entity",
    "missing_loss_history",
    "outdated_requirements",
    "distractor",
    "misnamed",
}


class TaskCandidate(BaseModel):
    client_id: str
    client_name: str
    legal_name: str
    account_id: str
    line_of_business: str
    target_year: int
    is_eo: bool
    has_noise: bool


class TaskCandidateSelector:
    """Pick candidate accounts, ~80% E&O / ~20% non-E&O, preferring noisy ones."""

    EO_FRACTION = 0.8

    def select(
        self, workspace: Workspace, requested_count: int, seed: int | None = None
    ) -> list[TaskCandidate]:
        if requested_count <= 0:
            return []
        rng = make_rng(seed) if seed is not None else None  # reserved for future variant selection

        client_by_id = {c.client_id: c for c in workspace.clients}
        noisy_doc_clients = {
            d.client_id
            for d in workspace.documents
            if any(tag in NOISE_TAGS for tag in (d.noise_tags or []))
        }

        all_cands: list[TaskCandidate] = []
        for account in workspace.accounts:
            client = client_by_id.get(account.client_id)
            if client is None:
                continue
            lobs = self._account_lobs(workspace, account)
            if not lobs:
                continue
            for lob in lobs[: len(account.active_lines)]:
                all_cands.append(
                    TaskCandidate(
                        client_id=account.client_id,
                        client_name=client.trading_name or client.legal_name,
                        legal_name=client.legal_name,
                        account_id=account.account_id,
                        line_of_business=lob,
                        target_year=account.renewal_year,
                        is_eo=(lob == EO_SLUG),
                        has_noise=account.client_id in noisy_doc_clients,
                    )
                )
        eo = sorted([c for c in all_cands if c.is_eo], key=self._sort_key)
        non_eo = sorted([c for c in all_cands if not c.is_eo], key=self._sort_key)

        target_eo = round(requested_count * self.EO_FRACTION)
        target_non_eo = requested_count - target_eo

        chosen_eo = eo[: max(target_eo, 1 if eo and not non_eo else target_eo)]
        chosen_non_eo = non_eo[:target_non_eo] if non_eo else []

        # If we're short on one side, backfill from the other (prefer noisy first).
        chosen = chosen_eo + chosen_non_eo
        if len(chosen) < requested_count:
            pool = [c for c in all_cands if c not in chosen]
            for c in pool:
                if len(chosen) >= requested_count:
                    break
                chosen.append(c)

        return sorted(chosen[:requested_count], key=self._sort_key)

    @staticmethod
    def _sort_key(c: TaskCandidate) -> tuple:
        # noisy candidates sort first (has_noise True -> 0); then stable ids.
        return (0 if c.has_noise else 1, c.account_id, c.client_id)

    @staticmethod
    def _account_lobs(workspace: Workspace, account) -> tuple[str, ...]:
        """Return all distinct LOBs from the account's current policies.

        Falls back to ``account.active_lines`` if no current policy yields a valid LOB.
        """
        lobs: list[str] = []
        seen: set[str] = set()
        for p in workspace.policies:
            if p.client_id == account.client_id and p.is_current_version:
                try:
                    lob = normalize_line_of_business(p.product)
                except ValueError:
                    continue
                if lob not in seen:
                    seen.add(lob)
                    lobs.append(lob)
        if not lobs:
            for line in account.active_lines:
                try:
                    lob = normalize_line_of_business(line)
                except ValueError:
                    continue
                if lob not in seen:
                    seen.add(lob)
                    lobs.append(lob)
        return tuple(lobs)
