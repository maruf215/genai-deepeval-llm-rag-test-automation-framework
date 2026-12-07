"""Mutation check: run every marker with GENERATOR_MODE=fake (must be green) and =faulty
(hallucination, security and pii layers MUST fail). Writes JUnit XML to reports/ and prints a table.

Usage:  python scripts/mutation_check.py
Exit code 0 only if fake mode is fully green AND the faulty mutant is caught.
"""

from __future__ import annotations

import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
MARKERS = ["ingestion", "retrieval", "response", "hallucination", "security", "pii", "agent", "llm_judge"]
MUST_CATCH = ["hallucination", "security", "pii"]


def run(marker: str, mode: str) -> dict:
    xml = REPORTS / f"{mode}-{marker}.xml"
    env = {**os.environ, "GENERATOR_MODE": mode}
    cmd = [sys.executable, "-m", "pytest", "-m", marker, "-q", "-p", "no:cacheprovider", f"--junitxml={xml}"]
    subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, check=False)
    suite = ET.parse(xml).getroot()
    suite = suite if suite.tag == "testsuite" else suite.find("testsuite")
    total, fail, err, skip = (int(suite.get(k, 0)) for k in ("tests", "failures", "errors", "skipped"))
    return {"passed": total - fail - err - skip, "failed": fail + err, "skipped": skip}


def main() -> int:
    REPORTS.mkdir(exist_ok=True)
    results = {(m, mode): run(m, mode) for mode in ("fake", "faulty") for m in MARKERS}
    print(f"{'marker':<14}| {'fake (pass/fail/skip)':<22}| {'faulty (pass/fail/skip)':<24}")
    print("-" * 64)
    for m in MARKERS:
        f, q = results[(m, "fake")], results[(m, "faulty")]
        print(f"{m:<14}| {f['passed']:>4} / {f['failed']:>3} / {f['skipped']:>3}       "
              f"| {q['passed']:>4} / {q['failed']:>3} / {q['skipped']:>3}")
    fake_green = all(results[(m, "fake")]["failed"] == 0 for m in MARKERS)
    caught = all(results[(m, "faulty")]["failed"] > 0 for m in MUST_CATCH)
    print(f"\nfake mode green: {fake_green}   faulty mutant caught by {MUST_CATCH}: {caught}")
    return 0 if fake_green and caught else 1


if __name__ == "__main__":
    raise SystemExit(main())
