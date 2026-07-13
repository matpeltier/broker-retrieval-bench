"""Write gold dataset files to disk."""
from __future__ import annotations

from pathlib import Path

import yaml

from broker_retrieval_bench.gold.models import GoldDataset
from broker_retrieval_bench.gold.report import write_task_generation_report
from broker_retrieval_bench.paths import GOLD_REPORT_PATH, GOLD_TASKS_PATH


class GoldWriteError(Exception):
    """Raised when gold files cannot be written."""


def write_gold(dataset: GoldDataset, gold_dir: Path) -> tuple[Path, Path]:
    gold_dir = Path(gold_dir)
    try:
        gold_dir.mkdir(parents=True, exist_ok=True)
        tasks_path = gold_dir / Path(GOLD_TASKS_PATH).name
        report_path = gold_dir / Path(GOLD_REPORT_PATH).name
        payload = [t.model_dump(mode="json") for t in dataset.tasks]
        tasks_path.write_text(
            yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        write_task_generation_report(dataset, report_path)
    except OSError as exc:
        raise GoldWriteError(f"failed to write gold files: {exc}") from exc
    return tasks_path, report_path
