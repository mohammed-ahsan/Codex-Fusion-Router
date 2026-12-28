"""Offline deterministic routing policy benchmark harness."""

import argparse
import json
from pathlib import Path

from fusion_router.routing_policy import plan
from fusion_router.turn_analysis import inspect_turn


CASES = (
    {"name": "simple-question", "prompt": "What is a Python decorator?", "min_workflow": "single"},
    {"name": "mechanical-summary", "prompt": "Summarize the following log: " + "error " * 1800,
     "min_workflow": "single"},
    {"name": "migration-risk", "prompt": "Plan a schema migration with rollback while writes continue.",
     "min_workflow": "critique"},
    {"name": "test-recovery", "prompt": "Fix the build and run the tests.", "min_workflow": "single"},
)


def run_benchmark():
    report = {"policy_version": None, "cases": [], "summary": {}}
    passed = 0
    for case in CASES:
        signals = inspect_turn(case["prompt"])
        decision = plan(signals)
        expected = case["min_workflow"]
        ok = decision.workflow == expected
        passed += int(ok)
        report["policy_version"] = decision.policy_version
        report["cases"].append({
            "name": case["name"],
            "expected_workflow": expected,
            "selected_workflow": decision.workflow,
            "roles": list(decision.roles),
            "risk": decision.risk,
            "confidence": decision.confidence,
            "passed": ok,
        })
    report["summary"] = {"passed": passed, "total": len(CASES),
                         "workflow_invocations": sum(len(item["roles"]) for item in report["cases"])}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write the JSON report to this path")
    args = parser.parse_args()
    report = run_benchmark()
    encoded = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(encoded + "\n", encoding="utf-8")
    else:
        print(encoded)
    return 0 if report["summary"]["passed"] == report["summary"]["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
