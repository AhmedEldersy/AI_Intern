import subprocess
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "evaluation" / "reports" / "test_report.md"
JUNIT = ROOT / "evaluation" / "reports" / "junit.xml"


def main() -> int:
    code = subprocess.call(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={JUNIT}"], cwd=ROOT
    )
    suites = ET.parse(JUNIT).getroot()
    cases = list(suites.iter("testcase"))
    rows: dict[str, dict[str, int]] = {}
    skipped: list[tuple[str, str]] = []
    failed: list[str] = []
    for case in cases:
        key = "project_1_rag" if "project_1_rag" in case.get("classname", "") else "project_2_agent"
        bucket = rows.setdefault(key, {"passed": 0, "failed": 0, "skipped": 0})
        if case.find("skipped") is not None:
            bucket["skipped"] += 1
            skipped.append((f"{case.get('classname')}::{case.get('name')}", case.find("skipped").get("message", "")))
        elif case.find("failure") is not None or case.find("error") is not None:
            bucket["failed"] += 1
            failed.append(f"{case.get('classname')}::{case.get('name')}")
        else:
            bucket["passed"] += 1
    total = {k: sum(r[k] for r in rows.values()) for k in ("passed", "failed", "skipped")}
    lines = [
        "# Test Report",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        "",
        "Command: `pytest` from the repository root. Offline tests need no network and no API key.",
        "",
        "| Suite | Passed | Failed | Skipped |",
        "|---|---|---|---|",
    ]
    for name, r in sorted(rows.items()):
        lines.append(f"| {name} | {r['passed']} | {r['failed']} | {r['skipped']} |")
    lines.append(f"| **total** | **{total['passed']}** | **{total['failed']}** | **{total['skipped']}** |")
    lines += ["", "## Tests that could not be run", ""]
    for name, reason in skipped:
        lines.append(f"- `{name}`: {reason}")
    if failed:
        lines += ["", "## Failures", ""] + [f"- `{f}`" for f in failed]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    JUNIT.unlink(missing_ok=True)
    print("\n".join(lines))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
