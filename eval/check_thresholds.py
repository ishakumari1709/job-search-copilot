"""CI/eval threshold gate: exits non-zero if any metric falls below target."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DEFAULT_REPORT_PATH = Path(__file__).resolve().parent / "report.json"

TARGETS: dict[str, float] = {
    "routing_accuracy": 0.90,
    "groundedness": 0.95,
    "task_success": 0.80,
}


def check_report(report_path: Path) -> bool:
    """Validate metrics in report_path against TARGETS. Returns True if all pass."""
    data = json.loads(report_path.read_text(encoding="utf-8"))
    metrics = data.get("metrics", data)

    all_ok = True
    for name, threshold in TARGETS.items():
        actual = float(metrics.get(name, 0.0))
        ok = actual >= threshold
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}: {actual:.4f} (target >= {threshold:.2f})")
        if not ok:
            all_ok = False
    return all_ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Check eval/report.json against quality targets")
    parser.add_argument("--report", default=str(DEFAULT_REPORT_PATH), help="Path to report.json")
    args = parser.parse_args()

    ok = check_report(Path(args.report))
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
