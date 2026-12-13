"""Evaluation runner for Job-Search Copilot (metrics, report.json, and Langfuse scores)."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

from app.graph import resume_approval, run_graph
from app.tools import find_ungrounded_skills

ROOT_DIR = Path(__file__).resolve().parent.parent
GOLDEN_PATH = ROOT_DIR / "eval" / "golden.json"
DEFAULT_REPORT_PATH = ROOT_DIR / "eval" / "report.json"


def _percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0-100) for a non-empty sorted list."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(ordered) - 1)
    if f == c:
        return ordered[f]
    return ordered[f] + (ordered[c] - ordered[f]) * (k - f)


def _select_stratified(cases: list[dict[str, Any]], limit: int | None) -> list[dict[str, Any]]:
    """Select up to `limit` cases stratified across categories when limit < len(cases)."""
    if limit is None or limit >= len(cases):
        return cases
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for c in cases:
        by_cat.setdefault(c.get("category", "other"), []).append(c)

    selected: list[dict[str, Any]] = []
    idx = 0
    cats = list(by_cat.keys())
    while len(selected) < limit:
        added = False
        for cat in cats:
            bucket = by_cat[cat]
            if idx < len(bucket) and len(selected) < limit:
                selected.append(bucket[idx])
                added = True
        if not added:
            break
        idx += 1
    return selected


def _gap_prf(predicted: list[str], expected: list[str]) -> tuple[float, float]:
    """Compute case-insensitive precision and recall for missing skills."""
    pred_set = {s.lower() for s in predicted}
    exp_set = {s.lower() for s in expected}
    if not exp_set and not pred_set:
        return 1.0, 1.0
    if not pred_set:
        return 0.0, 0.0
    if not exp_set:
        return 0.0, 1.0
    tp = len(pred_set & exp_set)
    return tp / len(pred_set), tp / len(exp_set)


def _log_langfuse_scores(
    case_id: str,
    routing_correct: float,
    groundedness: float,
    task_success: float,
) -> None:
    """Send eval scores to Langfuse if credentials are configured."""
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        return
    try:
        from app.observability import get_langfuse_client

        lf = get_langfuse_client()
        with lf.start_as_current_observation(as_type="span", name="eval_case") as span:
            span.update(
                metadata={
                    "case_id": case_id,
                    "session_id": f"eval-{case_id}",
                    "environment": os.getenv("APP_ENV", "eval"),
                }
            )
            trace_id = span.trace_id
        lf.create_score(trace_id=trace_id, name="routing_correct", value=routing_correct)
        lf.create_score(trace_id=trace_id, name="groundedness", value=groundedness)
        lf.create_score(trace_id=trace_id, name="task_success", value=task_success)
        lf.flush()
    except Exception:
        pass


def evaluate_cases(
    cases: list[dict[str, Any]],
    sleep_sec: float = 0.0,
    log_langfuse: bool = True,
) -> dict[str, Any]:
    """Run all evaluation cases and aggregate Section 11 metrics."""
    results: list[dict[str, Any]] = []
    latencies: list[float] = []
    gap_precisions: list[float] = []
    gap_recalls: list[float] = []

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        db_path = Path(tmpdir) / "eval_checkpoints.db"
        for i, case in enumerate(cases):
            cid = case["id"]
            tid = f"eval-{cid}-{int(time.time())}"
            t0 = time.perf_counter()
            state = run_graph(
                resume_text=case["resume_text"],
                query=case["query"],
                thread_id=tid,
                location=case.get("location"),
                db_path=db_path,
            )
            saw_interrupt = "__interrupt__" in state
            if saw_interrupt:
                state = resume_approval(thread_id=tid, approved=True, db_path=db_path)
            elapsed = time.perf_counter() - t0
            latencies.append(elapsed)

            actual_path = state.get("path_taken") or []
            expected_path = case.get("expected_path") or []
            routing_correct = float(actual_path == expected_path)

            profile = state.get("profile") or {}
            profile_skills = profile.get("skills") or []
            ungrounded = find_ungrounded_skills(profile_skills, case["resume_text"])
            groundedness = 1.0 if not ungrounded else 0.0

            is_failure_case = case.get("category") == "failure"
            if is_failure_case:
                task_success = float("fallback" in actual_path)
            else:
                task_success = float(
                    saw_interrupt
                    and bool(state.get("approved"))
                    and bool(state.get("draft"))
                    and "fallback" not in actual_path
                )

            if case.get("expected_missing_skills") is not None and not is_failure_case:
                pred_missing = (state.get("gaps") or {}).get("missing_skills") or []
                p, r = _gap_prf(pred_missing, case["expected_missing_skills"])
                gap_precisions.append(p)
                gap_recalls.append(r)

            if log_langfuse:
                _log_langfuse_scores(cid, routing_correct, groundedness, task_success)

            results.append(
                {
                    "id": cid,
                    "category": case.get("category"),
                    "routing_correct": routing_correct,
                    "groundedness": groundedness,
                    "task_success": task_success,
                    "actual_path": actual_path,
                    "expected_path": expected_path,
                    "latency_sec": round(elapsed, 3),
                    "errors": state.get("errors") or [],
                }
            )

            if sleep_sec > 0 and i < len(cases) - 1:
                time.sleep(sleep_sec)

    n = len(results) or 1
    metrics = {
        "total_cases": len(results),
        "routing_accuracy": round(sum(r["routing_correct"] for r in results) / n, 4),
        "gap_precision": round(statistics.mean(gap_precisions), 4) if gap_precisions else 1.0,
        "gap_recall": round(statistics.mean(gap_recalls), 4) if gap_recalls else 1.0,
        "groundedness": round(sum(r["groundedness"] for r in results) / n, 4),
        "task_success": round(sum(r["task_success"] for r in results) / n, 4),
        "latency_p50_sec": round(_percentile(latencies, 50), 3),
        "latency_p95_sec": round(_percentile(latencies, 95), 3),
        "fallback_rate": round(
            sum(1 for r in results if "fallback" in r["actual_path"]) / n, 4
        ),
        "tool_failure_rate": round(
            sum(1 for r in results if r["errors"]) / n, 4
        ),
    }
    return {"metrics": metrics, "cases": results}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Job-Search Copilot evaluation suite")
    parser.add_argument("--golden", default=str(GOLDEN_PATH), help="Path to golden.json")
    parser.add_argument("--output", default=str(DEFAULT_REPORT_PATH), help="Output report JSON")
    parser.add_argument("--limit", type=int, default=None, help="Max cases to run (stratified)")
    parser.add_argument("--sleep", type=float, default=0.5, help="Sleep seconds between cases")
    parser.add_argument("--no-langfuse", action="store_true", help="Disable Langfuse score logging")
    args = parser.parse_args()

    os.environ.setdefault("APP_ENV", "eval")
    all_cases = json.loads(Path(args.golden).read_text(encoding="utf-8"))
    selected = _select_stratified(all_cases, args.limit)

    report = evaluate_cases(
        selected,
        sleep_sec=args.sleep,
        log_langfuse=not args.no_langfuse,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
