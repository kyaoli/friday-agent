"""Recheck every saved solution, Friday replay and ledger total without model calls."""

import argparse
import json
from pathlib import Path

from . import exercises, paired
from ..live_budget import totals


def verify(root):
    report = json.loads((root / "report.json").read_text())
    ledger = root / "calls.sqlite3"
    rows = report["rows"]
    plan = json.loads((root / "plan.json").read_text())
    extended = plan.get("suite") == "engineering"
    if extended:
        from . import engineering
        ids = engineering.TASKS
        limit = engineering.EngineeringProvider.phase_limit
        if plan["tasks"] != ids or report["categories"] != engineering.categories(rows):
            raise ValueError("Category mismatch")
    else:
        ids = exercises.IDS
        limit = paired.PairedProvider.phase_limit
    expected = {(key, arm) for key in ids for arm in paired.ARMS}
    if {(row["task"], row["arm"]) for row in rows} != expected or len(rows) != len(expected):
        raise ValueError("Task inventory mismatch")
    for row in rows:
        task, arm = row["task"], row["arm"]
        location = root / task / arm
        grader = engineering.suite(task) if extended else exercises
        process = engineering.process_checks(task, arm, location) if extended else {}
        if process != row.get("process", {}):
            raise ValueError(f"{task}/{arm} process mismatch")
        checks = grader.grade(task, location / "workspace")
        if checks != row["checks"] or all(checks.values()) != row["artifact"]:
            raise ValueError(f"{task}/{arm} artifact mismatch")
        if (row["completed"] and row["artifact"] and all(process.values())) != row["passed"]:
            raise ValueError(f"{task}/{arm} completion mismatch")
        usage = totals(ledger, f"paired/{task}/{arm}")
        if usage != row["usage"] or usage["calls"] > limit:
            raise ValueError(f"{task}/{arm} usage mismatch")
        if arm == "friday":
            audit = paired.audit_friday(location / "state")
            if any(row[k] != v for k, v in audit.items()):
                raise ValueError(f"{task} replay mismatch")
    if (paired.summary(rows) != report["summary"] or totals(ledger) != report["ledger"]
            or sum(row["usage"]["calls"] for row in rows) != report["ledger"]["calls"]):
        raise ValueError("Report totals mismatch")
    print(f"Verified {len(rows)} outputs; session and call totals match.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    verify(parser.parse_args().root.resolve())
