"""CLI: grade one submission for one task and print JSON telemetry.

Exit codes: 0 pass, 1 fail, 2 harness or usage error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from harness.graders import leakage_check

ROOT = Path(__file__).resolve().parent.parent
GRADERS = {"leakage_check": leakage_check.check_source}


def run(task: str, submission: Path | None = None, tokens: int | None = None,
        tasks_dir: Path = ROOT / "tasks") -> dict:
    start = time.perf_counter()
    task_dir = tasks_dir / task
    config = json.loads((task_dir / "task.json").read_text(encoding="utf-8"))
    path = submission or task_dir / config["default_submission"]
    raw = path.read_bytes()
    findings, seeds = GRADERS[config["grader"]](raw.decode("utf-8", errors="replace"))
    return {
        "task": task,
        "submission": path.name,
        "submission_sha256": hashlib.sha256(raw).hexdigest(),
        "grader": config["grader"],
        "passed": not findings,
        "findings": [f.to_dict() for f in findings],
        "seed": seeds[0] if len(seeds) == 1 else (seeds or None),
        "runtime_ms": round((time.perf_counter() - start) * 1000, 3),
        # The harness makes no model calls. The caller reports agent token use.
        "tokens": tokens,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="harness.runner", description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--submission", type=Path, help="file to grade")
    parser.add_argument("--tokens", type=int, help="tokens the agent used")
    args = parser.parse_args(argv)
    try:
        report = run(args.task, args.submission, args.tokens)
    except (OSError, KeyError, json.JSONDecodeError) as exc:
        print(json.dumps({"task": args.task, "error": f"{type(exc).__name__}: {exc}"}),
              file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
