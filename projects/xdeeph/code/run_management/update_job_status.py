#!/usr/bin/env python3
"""Create the small, current xDeepH Slurm job snapshot.

Submission records are the discovery source.  Slurm is queried read-only and
the resulting CSV/Markdown files are projections; the submission records are
never rewritten.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


CSV_FIELDS = [
    "checked_at", "job_id", "array_job_id", "array_index", "task_type",
    "material", "experiment", "run_id", "basis_type", "basis_num",
    "submitted_at", "state", "reason", "node", "started_at", "finished_at",
    "source_record",
]
ACTIVE_STATES = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING"}
TERMINAL_STATES = {"COMPLETED", "FAILED", "CANCELLED"}
MAX_RECENT_ROWS = 500
RECENT_DAYS = 14


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def _text(value: Any) -> str:
    return "" if value is None else str(value)


def _iso(value: Any) -> str:
    return _text(value).strip()


def _parse_datetime(value: str) -> dt.datetime | None:
    if not value:
        return None
    try:
        parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=dt.timezone.utc)


def _state(value: str) -> str:
    value = value.strip().upper().split(" ", 1)[0]
    value = value.split("+", 1)[0]
    if value in {"PENDING", "SUSPENDED"}:
        return "PENDING"
    if value in {"RUNNING", "CONFIGURING", "COMPLETING"}:
        return "RUNNING"
    if value.startswith("CANCELLED"):
        return "CANCELLED"
    if value == "COMPLETED":
        return "COMPLETED"
    if value in {"FAILED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED",
                 "BOOT_FAIL", "DEADLINE"}:
        return "FAILED"
    return "UNKNOWN"


def _job_base(value: str) -> str:
    """Normalize squeue/sacct ids while retaining array elements."""
    value = value.strip().split(".", 1)[0]
    value = value.replace(";", "")
    return value


def _array_indices(value: Any) -> list[int]:
    if isinstance(value, int):
        return [value]
    if isinstance(value, list):
        result: list[int] = []
        for item in value:
            try:
                result.append(int(item))
            except (TypeError, ValueError):
                continue
        return sorted(set(result))
    text = _text(value).strip()
    if not text:
        return []
    result = []
    for part in text.split(","):
        match = re.fullmatch(r"(\d+)(?:-(\d+))?", part.strip())
        if not match:
            continue
        start, end = int(match.group(1)), int(match.group(2) or match.group(1))
        result.extend(range(start, end + 1))
    return sorted(set(result))


def _task_lookup(root: Path, experiment: str) -> dict[int, dict[str, Any]]:
    for name in ("tasks.json", "plan.json"):
        path = root / "experiments" / experiment / name
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        rows = payload if isinstance(payload, list) else payload.get("records", payload.get("tasks", []))
        if not isinstance(rows, list):
            continue
        result = {}
        for row in rows:
            if isinstance(row, dict) and row.get("index") is not None:
                try:
                    result[int(row["index"])] = row
                except (TypeError, ValueError):
                    pass
        if result:
            return result
    return {}


def _record_type(path: Path) -> str:
    return "training" if "training" in path.parts else "evaluation" if "evaluations" in path.parts else "analysis"


def _record_metadata(root: Path, path: Path, data: dict[str, Any]) -> dict[str, Any]:
    relative = path.relative_to(root).as_posix()
    parts = path.relative_to(root / "control").parts
    experiment = _text(data.get("experiment") or data.get("experiment_id"))
    if not experiment and len(parts) >= 2 and parts[0] in {"training", "evaluations"}:
        experiment = parts[1]
    run_id = _text(data.get("run_id"))
    if not run_id and "training" in path.parts and path.parent.name not in {"training", "evaluations"}:
        run_id = path.parent.name
    run_dir = _text(data.get("run_dir"))
    material = _text(data.get("material"))
    if not material:
        material = next((part for part in Path(run_dir).parts if part in {"CrI3", "NiBr2"}), "")
    basis_type = _text(data.get("basis_type"))
    basis_num = _text(data.get("basis_num"))
    match = re.search(r"basis-(bessel|gaussian)-n(\d+)", run_id or run_dir)
    if match:
        basis_type = basis_type or match.group(1)
        basis_num = basis_num or match.group(2)
    return {
        "source_record": relative,
        "task_type": _record_type(path),
        "experiment": experiment,
        "run_id": run_id,
        "material": material,
        "basis_type": basis_type,
        "basis_num": basis_num,
        "submitted_at": _iso(data.get("submitted_at") or data.get("submit_time")),
    }


def discover_submissions(root: Path, recent_days: int = RECENT_DAYS,
                         max_rows: int = MAX_RECENT_ROWS) -> list[dict[str, Any]]:
    """Discover only job ids recorded under this xDeepH control tree."""
    candidates: list[dict[str, Any]] = []
    cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=recent_days)
    # Prune excluded trees before traversal, especially the growing GitHub mirrors.
    # Filtering rglob results still enumerated every directory in those mirrors.
    excluded = {"github-sync", "restructure", "cleanup", "jobs", "submission-history"}
    paths = []
    for directory, children, files in os.walk(root / "control", followlinks=False):
        children[:] = [name for name in children if name not in excluded]
        paths.extend(Path(directory) / name for name in files
                     if "submission" in name and name.endswith(".json"))
    for path in sorted(paths):
        relative_control = path.relative_to(root / "control")
        if (not path.is_file() or path.name.endswith("-response.json")
                or "submission-history" in path.parts
                or any(part in {"github-sync", "restructure", "cleanup", "jobs"}
                       for part in relative_control.parts)):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict) or not data.get("job_id"):
            continue
        raw_job_id = _text(data["job_id"]).strip()
        array_spec = re.fullmatch(r"(\d+)(?:\[([^]]+)\])?(?:%\d+)?", raw_job_id)
        job_id = _job_base(raw_job_id if array_spec is None else array_spec.group(1))
        if not re.fullmatch(r"\d+(?:_\d+)?", job_id):
            continue
        metadata = _record_metadata(root, path, data)
        task_lookup = _task_lookup(root, metadata["experiment"])
        indices = _array_indices(data.get("indices"))
        if not indices:
            indices = _array_indices(data.get("array_indices"))
        if not indices and array_spec is not None:
            indices = _array_indices(array_spec.group(2))
        entries = indices or [None]
        for index in entries:
            item = dict(metadata)
            if index is not None:
                item.update({key: _text(value) for key, value in task_lookup.get(index, {}).items()
                             if key in {"material", "run_id", "basis_type", "basis_num"}})
                item["array_job_id"] = job_id.split("_", 1)[0]
                item["array_index"] = str(index)
                item["job_id"] = f"{item['array_job_id']}_{index}"
            else:
                item["array_job_id"] = ""
                item["array_index"] = ""
                item["job_id"] = job_id
            item["record_status"] = _text(data.get("status"))
            item["_record_mtime"] = path.stat().st_mtime
            submitted = _parse_datetime(item["submitted_at"])
            item["_recent"] = submitted is not None and submitted >= cutoff or submitted is None and dt.datetime.fromtimestamp(item["_record_mtime"], dt.timezone.utc) >= cutoff
            candidates.append(item)

    # Keep the newest record for a repeated job id, while retaining all array elements.
    newest: dict[str, dict[str, Any]] = {}
    for item in candidates:
        old = newest.get(item["job_id"])
        if old is None or item["_record_mtime"] >= old["_record_mtime"]:
            newest[item["job_id"]] = item
    return sorted(newest.values(), key=lambda item: (item["job_id"], item["source_record"]))


def parse_queue_output(output: str) -> dict[str, dict[str, str]]:
    states: dict[str, dict[str, str]] = {}
    for line in output.splitlines():
        fields = line.rstrip("\n").split("|", 9)
        if len(fields) < 10:
            continue
        job, array_master, array_id, array_index, state, node, started, submitted, reason, _name = fields
        job = _job_base(job)
        if array_index and array_index != "N/A" and array_id and array_id != "N/A":
            key = f"{_job_base(array_id)}_{array_index}"
        else:
            key = job
        normalized = _state(state)
        states[key] = {"state": normalized, "node": node, "started_at": started if started != "N/A" else "",
                       "submitted_at": submitted if submitted != "N/A" else "",
                       "reason": "" if normalized == "RUNNING" else reason.strip(" ()")}
    return states


def parse_accounting_output(output: str) -> dict[str, dict[str, str]]:
    states: dict[str, dict[str, str]] = {}
    for line in output.splitlines():
        fields = line.rstrip("\n").split("|", 6)
        if len(fields) < 7:
            continue
        job, state, node, started, finished, submitted, reason = fields
        key = _job_base(job)
        states[key] = {"state": _state(state), "node": node if node != "Unknown" else "",
                       "started_at": started if started != "Unknown" else "",
                       "finished_at": finished if finished != "Unknown" else "",
                       "submitted_at": submitted if submitted != "Unknown" else "",
                       "reason": reason.strip(" ()")}
    return states


def _run(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, capture_output=True, text=True, check=False, timeout=30)


def query_slurm(job_ids: Iterable[str], runner=_run) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]], str | None, str | None]:
    queue_args = ["squeue", "-r", "-u", "lws", "-h", "-o", "%i|%A|%F|%K|%T|%N|%S|%V|%R|%j"]
    try:
        queue_result = runner(queue_args)
    except Exception as exc:
        return {}, {}, f"squeue query failed: {type(exc).__name__}: {exc}", "accounting not queried"
    if queue_result.returncode != 0:
        error = queue_result.stderr.strip() or f"exit {queue_result.returncode}"
        return {}, {}, f"squeue query failed: {error}", "accounting not queried"
    queue = parse_queue_output(queue_result.stdout)
    ids = sorted({_job_base(job_id) for job_id in job_ids})
    if not ids:
        return queue, {}, None, "no job ids"
    account_args = ["sacct", "-X", "-n", "-P", "-o", "JobID,State,Node,Start,End,Submit,Reason", "-j", ",".join(ids)]
    try:
        account_result = runner(account_args)
    except Exception as exc:
        return queue, {}, None, f"sacct query failed: {type(exc).__name__}: {exc}"
    if account_result.returncode != 0:
        error = account_result.stderr.strip() or f"exit {account_result.returncode}"
        return queue, {}, None, f"sacct query failed: {error}"
    return queue, parse_accounting_output(account_result.stdout), None, None


def _row_base(item: dict[str, Any], checked_at: str) -> dict[str, str]:
    return {field: _text(item.get(field)) for field in CSV_FIELDS} | {"checked_at": checked_at}


def build_rows(submissions: list[dict[str, Any]], queue: dict[str, dict[str, str]], accounting: dict[str, dict[str, str]],
               *, checked_at: str | None = None, queue_error: str | None = None,
               accounting_error: str | None = None, previous_rows: list[dict[str, str]] | None = None) -> list[dict[str, str]]:
    checked_at = checked_at or utc_now()
    previous = {row.get("job_id", ""): row for row in (previous_rows or [])}
    rows: list[dict[str, str]] = []
    for item in submissions:
        row = _row_base(item, checked_at)
        key = item["job_id"]
        slurm = queue.get(key) or accounting.get(key)
        if slurm:
            row.update({field: _text(slurm.get(field, row.get(field, ""))) for field in
                        ("state", "reason", "node", "started_at", "finished_at", "submitted_at")})
            if item.get("submitted_at"):
                row["submitted_at"] = _text(item["submitted_at"])
        elif queue_error:
            old = previous.get(key)
            if old:
                row.update(old)
                row["reason"] = f"refresh failed; previous state retained: {queue_error}"
            else:
                row["state"] = "UNKNOWN"
                row["reason"] = queue_error
        elif accounting_error:
            row["state"] = "UNKNOWN"
            row["reason"] = "not in current queue; accounting unavailable"
        else:
            explicit = _state(_text(item.get("record_status")))
            if explicit in TERMINAL_STATES:
                row["state"] = explicit
                row["reason"] = "submission record"
            else:
                row["state"] = "UNKNOWN"
                row["reason"] = "not in current queue; no accounting record"
        rows.append(row)
    return sorted(rows, key=lambda row: (int(row["array_job_id"] or row["job_id"].split("_", 1)[0]),
                                         int(row["array_index"] or -1)))


def _group_rows(rows: Iterable[dict[str, str]]) -> list[tuple[str, list[dict[str, str]]]]:
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[row["array_job_id"] or row["job_id"]].append(row)
    return sorted(groups.items(), key=lambda pair: pair[0])


def _group_display(key: str, group: list[dict[str, str]]) -> dict[str, str]:
    if not group[0]["array_job_id"]:
        row = group[0]
        return {"job": row["job_id"], "type": row["task_type"], "material": row["material"],
                "model": row["run_id"] or row["experiment"], "state": row["state"], "node": row["node"]}
    counts = Counter(row["state"] for row in group)
    state = ", ".join(f"{name}: {counts[name]}" for name in ("RUNNING", "PENDING", "COMPLETED", "FAILED", "CANCELLED", "UNKNOWN") if counts[name])
    materials = sorted({row["material"] for row in group if row["material"]})
    nodes = sorted({row["node"] for row in group if row["node"]})
    return {"job": f"{key} (array)", "type": group[0]["task_type"], "material": "/".join(materials),
            "model": group[0]["experiment"], "state": state, "node": ", ".join(nodes)}


def _table(rows: list[dict[str, str]]) -> list[str]:
    lines = ["| Job | Type | Material | Model / Run | State | Node |", "|---|---|---|---|---|---|"]
    for row in rows:
        lines.append("| {job} | {type} | {material} | {model} | {state} | {node} |".format(**row))
    return lines if len(rows) else ["No jobs."]


def render_markdown(rows: list[dict[str, str]], last_checked: str, refresh_note: str | None = None) -> str:
    grouped = {key: _group_display(key, group) for key, group in _group_rows(rows)}
    lines = ["# Current xDeepH Jobs", "", f"Last checked: {last_checked}"]
    if refresh_note:
        lines += [f"", f"Refresh note: {refresh_note}"]
    for title, states in (("Running", {"RUNNING"}), ("Pending", {"PENDING"}), ("Unknown / needs checking", {"UNKNOWN"})):
        selected = []
        for key, group in _group_rows(rows):
            if any(row["state"] in states for row in group):
                selected.append(grouped[key])
        lines += ["", f"## {title}", ""] + _table(selected)
    recent_groups = sorted(grouped.values(), key=lambda row: row["job"], reverse=True)[:8]
    lines += ["", "## Recently submitted", ""] + _table(recent_groups)
    lines.append("")
    return "\n".join(lines)


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def update_snapshot(root: Path, *, recent_days: int = RECENT_DAYS, runner=_run) -> dict[str, Any]:
    root = Path(root)
    jobs = root / "control" / "jobs"
    csv_path, md_path = jobs / "current.csv", jobs / "current.md"
    previous = _read_csv(csv_path)
    submissions = discover_submissions(root, recent_days=recent_days)
    # Active jobs are always retained; recent records provide the bounded context.
    queue, accounting, queue_error, accounting_error = query_slurm((item["job_id"] for item in submissions), runner=runner)
    active_ids = set(queue)
    previous_ids = {row.get("job_id", "") for row in previous}
    submissions = [item for item in submissions
                   if item["job_id"] in active_ids or item.get("_recent")
                   or queue_error and item["job_id"] in previous_ids]
    rows = build_rows(submissions, queue, accounting, checked_at=utc_now(), queue_error=queue_error,
                      accounting_error=accounting_error, previous_rows=previous)
    jobs.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows[:MAX_RECENT_ROWS])
    if queue_error:
        note = f"Slurm refresh failed; previous states were retained where available ({queue_error.split(':', 1)[0]})."
    elif accounting_error:
        note = "Slurm accounting unavailable; jobs absent from the current queue are UNKNOWN."
    else:
        note = None
    last_checked = max((row["checked_at"] for row in rows), default=utc_now())
    md_path.write_text(render_markdown(rows[:MAX_RECENT_ROWS], last_checked, note), encoding="utf-8")
    return {"rows": len(rows), "checked_at": last_checked, "queue_error": queue_error, "accounting_error": accounting_error}


def main() -> int:
    parser = argparse.ArgumentParser(description="Refresh the current xDeepH Slurm job snapshot")
    parser.add_argument("--project-root", default="/share/lws/projects/xdeeph", type=Path)
    parser.add_argument("--recent-days", default=RECENT_DAYS, type=int)
    args = parser.parse_args()
    print(json.dumps(update_snapshot(args.project_root, recent_days=args.recent_days), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
