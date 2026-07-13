"""Human-readable generation_report.md."""
from __future__ import annotations

from collections import Counter

from broker_retrieval_bench.models import Workspace


def build_report(ws: Workspace, manifest: dict, duration_s: float) -> str:
    docs = ws.documents
    by_source = Counter(d.source_system.value for d in docs)
    by_format = Counter(d.format.value for d in docs)
    by_type = Counter(d.document_type.value for d in docs)
    tags = Counter(t for d in docs for t in d.noise_tags)
    lines_clients = Counter(
        line for a in ws.accounts for line in a.active_lines)

    def _count(tag: str) -> int:
        return tags.get(tag, 0)

    lines = []
    lines.append("# Synthetic Workspace Generation Report\n")
    lines.append(f"- Clients: {len(ws.clients)}")
    lines.append(f"- Total files: {len(docs)}")
    lines.append(f"- Generation duration (s): {duration_s:.2f}")
    lines.append(f"- OpenRouter model: {ws.config.text_model}")
    lines.append(f"- Random seed: {ws.config.random_seed}")
    lines.append(f"- Concurrency: {ws.config.gen_concurrency}")
    lines.append("\n## Files by source")
    lines += [f"- {k}: {v}" for k, v in sorted(by_source.items())]
    lines.append("\n## Files by format")
    lines += [f"- {k}: {v}" for k, v in sorted(by_format.items())]
    lines.append("\n## Files by document type")
    lines += [f"- {k}: {v}" for k, v in sorted(by_type.items())]
    lines.append("\n## Clients by insurance line")
    lines += [f"- {k}: {v}" for k, v in sorted(lines_clients.items())]
    lines.append("\n## Noise summary")
    lines.append(f"- stale versions: {_count('stale_version')}")
    lines.append(f"- duplicates: {_count('duplicate')}")
    lines.append(f"- misnamed files: {_count('misnamed')}")
    lines.append(f"- missing loss history: {_count('missing_loss_history')}")
    lines.append(f"- contradictory revenue: {_count('contradictory_revenue')}")
    lines.append(f"- distractors: {sum(1 for d in docs if d.is_distractor)}")
    lines.append(f"- wrong-entity docs: {_count('wrong_entity')}")
    lines.append(f"- outdated requirements: {_count('outdated_requirements')}")
    return "\n".join(lines) + "\n"
