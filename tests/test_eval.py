"""Unit tests for Phase 8 evaluation dataset, runner metrics, and threshold gate."""

import json
from pathlib import Path
from unittest.mock import patch

from eval.check_thresholds import check_report
from eval.run_eval import GOLDEN_PATH, _gap_prf, _select_stratified, evaluate_cases


def test_golden_dataset_structure() -> None:
    cases = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    assert len(cases) == 30
    counts: dict[str, int] = {}
    for c in cases:
        counts[c["category"]] = counts.get(c["category"], 0) + 1
    assert counts == {"happy": 10, "missing_skills": 10, "edge": 5, "failure": 5}


def test_select_stratified_and_gap_prf() -> None:
    cases = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    subset = _select_stratified(cases, limit=10)
    assert len(subset) == 10
    assert len({c["category"] for c in subset}) == 4

    p, r = _gap_prf(["Docker", "Qdrant"], ["docker", "LangGraph"])
    assert p == 0.5 and r == 0.5


def test_evaluate_cases_and_check_thresholds(tmp_path: Path) -> None:
    cases = [
        {
            "id": "c1",
            "category": "happy",
            "resume_text": "Python FastAPI engineer with 3 years experience.",
            "query": "Python",
            "location": None,
            "expected_path": ["parse_resume", "fetch_jobs", "retrieve_similar", "score", "gap_analysis", "draft_summary", "human_approval"],
            "expected_missing_skills": [],
        },
        {
            "id": "c2",
            "category": "failure",
            "resume_text": "hi",
            "query": "Python",
            "location": None,
            "expected_path": ["parse_resume", "fallback"],
            "expected_missing_skills": [],
        },
    ]

    def _fake_run(resume_text, query, thread_id, location=None, db_path=None):
        if len(resume_text) < 10:
            return {"path_taken": ["parse_resume", "fallback"], "errors": ["short"]}
        return {
            "__interrupt__": [{"value": "approve"}],
            "path_taken": ["parse_resume", "fetch_jobs", "retrieve_similar", "score", "gap_analysis", "draft_summary", "human_approval"],
            "profile": {"skills": ["Python", "FastAPI"]},
            "gaps": {"missing_skills": []},
            "draft": "Experienced Python and FastAPI engineer.",
            "errors": [],
        }

    def _fake_resume(thread_id, approved, db_path=None):
        return {
            "approved": approved,
            "path_taken": ["parse_resume", "fetch_jobs", "retrieve_similar", "score", "gap_analysis", "draft_summary", "human_approval"],
            "profile": {"skills": ["Python", "FastAPI"]},
            "gaps": {"missing_skills": []},
            "draft": "Experienced Python and FastAPI engineer.",
            "errors": [],
        }

    with (
        patch("eval.run_eval.run_graph", side_effect=_fake_run),
        patch("eval.run_eval.resume_approval", side_effect=_fake_resume),
    ):
        report = evaluate_cases(cases, log_langfuse=False)

    assert report["metrics"]["routing_accuracy"] == 1.0
    assert report["metrics"]["groundedness"] == 1.0
    assert report["metrics"]["task_success"] == 1.0

    report_file = tmp_path / "report.json"
    report_file.write_text(json.dumps(report), encoding="utf-8")
    assert check_report(report_file) is True

    bad_report = tmp_path / "bad_report.json"
    bad_report.write_text(
        json.dumps({"metrics": {"routing_accuracy": 0.5, "groundedness": 0.9, "task_success": 0.5}}),
        encoding="utf-8",
    )
    assert check_report(bad_report) is False
