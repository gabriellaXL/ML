"""Deterministic experiment queue runner.

This script is intentionally boring: it reads a YAML queue, runs pending
experiments through the existing harness, records results, and stops at human
gates such as Kaggle submission review.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from average_predictions import average_runs
from run_experiment import run_experiment


DEFAULT_QUEUE = Path("experiment_queue.yaml")
DONE_STATUSES = {"done", "skipped"}
STOP_STATUSES = {"failed", "blocked"}


def utc_now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Queue file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Queue must be a mapping: {path}")
    data.setdefault("tasks", [])
    if not isinstance(data["tasks"], list):
        raise ValueError("Queue field `tasks` must be a list")
    return data


def save_yaml(data: dict[str, Any], path: Path) -> None:
    path.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def metric_summary(metrics: dict[str, Any]) -> dict[str, float]:
    overall = metrics.get("overall", {})
    keys = [
        "mean_q_error",
        "median_q_error",
        "p95_q_error",
        "p99_q_error",
        "max_q_error",
    ]
    return {key: float(overall[key]) for key in keys if key in overall}


def task_by_id(tasks: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    mapping: dict[str, dict[str, Any]] = {}
    for task in tasks:
        task_id = task.get("id")
        if not task_id:
            raise ValueError("Every queue task must have an `id`")
        if task_id in mapping:
            raise ValueError(f"Duplicate queue task id: {task_id}")
        mapping[str(task_id)] = task
    return mapping


def resolve_path(project_root: Path, value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return project_root / path


def resolve_member_run_dirs(
    task: dict[str, Any],
    tasks_by_id: dict[str, dict[str, Any]],
    project_root: Path,
) -> list[Path]:
    if "member_run_dirs" in task:
        return [resolve_path(project_root, item) for item in task["member_run_dirs"]]

    member_task_ids = task.get("member_task_ids", [])
    if not member_task_ids:
        raise ValueError(
            f"Average task {task.get('id')!r} needs `member_task_ids` or `member_run_dirs`"
        )

    run_dirs: list[Path] = []
    for member_id in member_task_ids:
        member = tasks_by_id.get(str(member_id))
        if member is None:
            raise ValueError(f"Unknown average member task id: {member_id}")
        if member.get("status") != "done":
            raise ValueError(f"Average member is not done yet: {member_id}")
        run_dir = member.get("run_dir")
        if not run_dir:
            raise ValueError(f"Average member has no recorded run_dir: {member_id}")
        run_dirs.append(resolve_path(project_root, run_dir))
    return run_dirs


def run_one_task(
    task: dict[str, Any],
    tasks_by_id: dict[str, dict[str, Any]],
    project_root: Path,
    dry_run: bool,
) -> str:
    task_kind = task.get("kind", "experiment")
    task_id = task.get("id", "<unknown>")

    if dry_run:
        return "would_block" if task_kind == "human_gate" else "would_run"

    if task_kind == "human_gate":
        task["status"] = "blocked"
        task["blocked_at"] = utc_now()
        task.setdefault(
            "message",
            "Human review required before continuing this queue.",
        )
        return "blocked"

    if task_kind == "experiment":
        config_path = resolve_path(project_root, task["config"])
        result = run_experiment(config_path=config_path, project_root=project_root)
        task["status"] = "done"
        task["finished_at"] = utc_now()
        task["run_id"] = result["run_id"]
        task["run_dir"] = str(Path(result["run_dir"]).relative_to(project_root))
        task["submission_path"] = str(
            Path(result["submission_path"]).relative_to(project_root)
        )
        task["metrics"] = metric_summary(result["metrics"])
        return "done"

    if task_kind == "average":
        output_dir = resolve_path(project_root, task["output_dir"])
        sample_submission = resolve_path(
            project_root,
            task.get("sample_submission", "data/sample_submission.csv"),
        )
        run_dirs = resolve_member_run_dirs(task, tasks_by_id, project_root)
        metrics = average_runs(
            run_dirs=run_dirs,
            output_dir=output_dir,
            sample_submission_path=sample_submission,
        )
        task["status"] = "done"
        task["finished_at"] = utc_now()
        task["run_id"] = metrics["run_id"]
        task["run_dir"] = str(output_dir.relative_to(project_root))
        task["submission_path"] = str((output_dir / "submission.csv").relative_to(project_root))
        task["metrics"] = metric_summary(metrics)
        return "done"

    raise ValueError(f"Unsupported task kind for {task_id!r}: {task_kind!r}")


def run_queue(
    queue_path: Path,
    project_root: Path,
    dry_run: bool = False,
    max_tasks: int | None = None,
) -> dict[str, Any]:
    project_root = project_root.resolve()
    queue_path = resolve_path(project_root, queue_path)
    queue = load_yaml(queue_path)
    queue.setdefault("updated_at", utc_now())

    tasks = queue["tasks"]
    tasks_by_id = task_by_id(tasks)
    completed_this_turn = 0
    events: list[dict[str, Any]] = []

    for task in tasks:
        status = str(task.get("status", "pending"))
        if status in DONE_STATUSES:
            continue
        if status in STOP_STATUSES:
            events.append({"id": task["id"], "status": status, "action": "stop_existing"})
            break
        if status != "pending":
            raise ValueError(f"Unsupported status for task {task['id']!r}: {status!r}")
        if max_tasks is not None and completed_this_turn >= max_tasks:
            break

        if not dry_run:
            task["started_at"] = utc_now()
        try:
            outcome = run_one_task(task, tasks_by_id, project_root, dry_run=dry_run)
            events.append({"id": task["id"], "status": task.get("status"), "action": outcome})
            if dry_run:
                if outcome == "would_block":
                    break
                continue
            queue["updated_at"] = utc_now()
            save_yaml(queue, queue_path)
            if outcome == "blocked":
                break
            completed_this_turn += 1
        except Exception as exc:  # pragma: no cover - exact traceback is environment-specific
            task["status"] = "failed"
            task["failed_at"] = utc_now()
            task["error"] = f"{type(exc).__name__}: {exc}"
            task["traceback"] = traceback.format_exc(limit=12)
            queue["updated_at"] = utc_now()
            save_yaml(queue, queue_path)
            events.append({"id": task["id"], "status": "failed", "error": task["error"]})
            break

    summary = {
        "queue": str(queue_path),
        "dry_run": dry_run,
        "completed_tasks": completed_this_turn,
        "events": events,
    }
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run pending experiment queue tasks.")
    parser.add_argument("--queue", type=Path, default=DEFAULT_QUEUE)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-tasks", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_queue(
        queue_path=args.queue,
        project_root=args.project_root,
        dry_run=args.dry_run,
        max_tasks=args.max_tasks,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
