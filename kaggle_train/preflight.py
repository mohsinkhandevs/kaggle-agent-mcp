"""Read-only Kaggle checks for a locally prepared job."""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .runner import KaggleCLI, TrainingError


_INPUT_COMMANDS = {
    "datasets": ("datasets", "files"),
    "competitions": ("competitions", "files"),
    "kernel_sources": ("kernels", "files"),
    "model_sources": ("models", "instances", "versions", "files"),
}


def _rows(output: str, empty: tuple[str, ...] = ()) -> list[dict[str, Any]]:
    if output in empty:
        return []
    while output.startswith("Next Page Token = "):
        _, _, output = output.partition("\n")
    try:
        rows = json.loads(output.lstrip())
    except ValueError:
        raise TrainingError(output[:500] or "Kaggle returned no structured information.") from None
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise TrainingError("Kaggle returned an unexpected response.")
    return rows


def _quota(
    kaggle: KaggleCLI, workspace: Path, resource: str, runtime: int | None,
) -> dict[str, Any]:
    try:
        output = kaggle.run("quota", "--format", "json", timeout=20, cwd=workspace)
        rows = _rows(output)
        quota = next((row for row in rows if str(row.get("resource", "")).lower() == resource), None)
        if quota is None:
            raise TrainingError(f"Kaggle did not return a {resource.upper()} quota row.")
        remaining = re.fullmatch(r"(\d+(?:\.\d+)?)h?", str(quota.get("remaining", "")))
        if remaining is None:
            raise TrainingError("Kaggle did not return remaining quota in hours.")
    except TrainingError as error:
        return {"kind": "quota", "status": "unverified", "resource": resource, "detail": str(error)}
    hours = float(remaining[1])
    result = {
        "kind": "quota", "status": "available" if hours else "blocked",
        "resource": resource, "remaining_hours": hours, "refresh_at": quota.get("refreshAt"),
    }
    if not hours:
        result["detail"] = "The displayed quota is exhausted. Wait for refresh or choose an available accelerator."
    elif runtime and runtime / 3600 > hours:
        result["status"] = "review"
        result["detail"] = "The requested runtime ceiling exceeds remaining quota. Reduce it or checkpoint the job."
    return result


def _input(
    kaggle: KaggleCLI, workspace: Path, kind: str, reference: str,
) -> dict[str, Any]:
    result = {"kind": kind, "reference": reference, "status": "available"}
    try:
        output = kaggle.run(
            *_INPUT_COMMANDS[kind], reference, "--page-size", "1", "--format", "json",
            timeout=20, cwd=workspace,
        )
        rows = _rows(output, ("No files found", "No files found."))
    except TrainingError as error:
        detail = str(error)
        denied = bool(re.search(r"\b(?:401|403|404|not found|permission denied)\b", detail, re.I))
        return {**result, "status": "blocked" if denied else "unverified", "detail": detail}
    if not rows:
        return {**result, "status": "review", "detail": "The reference has no files listed by Kaggle."}
    if kind == "competitions":
        try:
            output = kaggle.run(
                "competitions", "list", "--group", "entered", "--search", reference, "--format", "json",
                "--page-size", "50", timeout=20, cwd=workspace,
            )
            entered = _rows(output, ("No competitions found", "No competitions found."))
            if not any(
                str(row.get("ref", "")).rstrip("/").rsplit("/", 1)[-1].casefold() == reference
                for row in entered
            ):
                return {
                    **result, "status": "review",
                    "detail": "The files are listed, but this competition is absent from entered results. "
                    "Join and accept its rules on Kaggle if required.",
                }
        except TrainingError as error:
            return {**result, "status": "unverified", "detail": str(error)}
    return result


def check_resources(kaggle: KaggleCLI, workspace: Path, plan: dict[str, Any]) -> dict[str, Any]:
    """Check references and quota without transferring data or starting compute."""
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = []
        if plan["accelerator"] != "cpu":
            pending.append(pool.submit(
                _quota, kaggle, workspace, plan["accelerator"], plan["max_runtime_seconds"],
            ))
        for kind in _INPUT_COMMANDS:
            for reference in plan[kind]:
                pending.append(pool.submit(_input, kaggle, workspace, kind, reference))
        checks = [query.result() for query in pending]
    statuses = {check["status"] for check in checks}
    status = "blocked" if "blocked" in statuses else "review" if statuses - {"available"} else "ready"
    return {**plan, "status": status, "remote_checks": checks}
