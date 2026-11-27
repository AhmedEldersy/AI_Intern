import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from common.config import ROOT, Settings, get_settings
from project_2_agent.app.core.agent import StudyAgent
from project_2_agent.app.evaluation.offline_llm import OfflineStudyLLM

SCENARIOS_PATH = ROOT / "evaluation" / "agent_scenarios.json"
REPORTS_DIR = ROOT / "evaluation" / "reports"


def check_turn(expect: dict, response, agent: StudyAgent, session_id: str) -> dict:
    checks = {
        "intent": response.intent == expect["intent"],
        "tool": response.tool_used == expect["tool"],
        "status": response.status == expect["status"],
        "content": all(text.lower() in response.response.lower() for text in expect.get("contains", []))
        and not any(text.lower() in response.response.lower() for text in expect.get("not_contains", [])),
    }
    if "trace_contains" in expect:
        checks["trace"] = all(any(t in step for step in response.trace) for t in expect["trace_contains"])
    context = agent.history(session_id).context
    if "active_quiz" in expect:
        checks["state"] = context.has_active_quiz == expect["active_quiz"]
    if "context_topics" in expect:
        checks["state"] = checks.get("state", True) and context.topics == expect["context_topics"]
    return checks


def run(mode: str = "offline") -> dict:
    spec = json.loads(SCENARIOS_PATH.read_text(encoding="utf-8"))
    settings = Settings() if mode == "offline" else get_settings()
    results = []
    for scenario in spec["scenarios"]:
        if mode == "live":
            from common.llm import GroqLLM

            if scenario.get("llm"):
                continue
            llm = GroqLLM(settings)
        else:
            llm = OfflineStudyLLM(
                fail_tasks=scenario.get("llm", {}).get("fail_tasks", ()),
                malformed=scenario.get("llm", {}).get("malformed"),
            )
        agent = StudyAgent(llm, settings)
        session_id = None
        turns = []
        for turn in scenario["turns"]:
            response = agent.chat(turn["message"], session_id)
            session_id = response.session_id
            checks = check_turn(turn["expect"], response, agent, session_id)
            turns.append(
                {
                    "message": turn["message"],
                    "intent": response.intent,
                    "tool_used": response.tool_used,
                    "status": response.status,
                    "steps": response.steps,
                    "trace": response.trace,
                    "checks": checks,
                    "passed": all(checks.values()),
                    "response_excerpt": response.response[:300],
                }
            )
        results.append(
            {
                "id": scenario["id"],
                "category": scenario["category"],
                "description": scenario["description"],
                "turns": turns,
                "passed": all(t["passed"] for t in turns),
            }
        )
    all_turns = [t for r in results for t in r["turns"]]

    def tally(key: str) -> str:
        relevant = [t for t in all_turns if key in t["checks"]]
        return f"{sum(t['checks'][key] for t in relevant)}/{len(relevant)}"

    summary = {
        "intent_recognition": tally("intent"),
        "tool_selection": tally("tool"),
        "status_and_error_handling": tally("status"),
        "output_content": tally("content"),
        "state_checks": tally("state"),
        "workflows_completed": f"{sum(r['passed'] for r in results)}/{len(results)}",
    }
    return {
        "mode": mode,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "summary": summary,
        "scenarios": results,
    }


def render_markdown(report: dict) -> str:
    lines = [f"# Agent Evaluation Report ({report['mode']})", "", f"Generated: {report['generated_at']}", ""]
    if report["mode"] == "offline":
        lines += [
            "Components: rule-based intent classifier and deterministic stand-in tool generators.",
            "This run validates graph routing, state, validation, retries, error handling and rendering.",
            "It does not measure Groq model quality; run `--mode live` with GROQ_API_KEY for that.",
            "",
        ]
    lines += ["## Summary", "", "| Metric | Passed |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in report["summary"].items()]
    lines += ["", "## Scenarios", "", "| Scenario | Category | Turns | Result |", "|---|---|---|---|"]
    for r in report["scenarios"]:
        lines.append(f"| {r['id']} | {r['category']} | {len(r['turns'])} | {'PASS' if r['passed'] else 'FAIL'} |")
    lines += ["", "## Details", ""]
    for r in report["scenarios"]:
        lines += [f"### {r['id']}", r["description"], ""]
        for t in r["turns"]:
            failed = [k for k, v in t["checks"].items() if not v]
            lines += [
                f"- Message: `{t['message']}`",
                f"  - intent={t['intent']} tool={t['tool_used']} status={t['status']} steps={t['steps']}",
                f"  - trace: {' > '.join(t['trace'])}",
                f"  - result: {'PASS' if t['passed'] else 'FAIL (' + ', '.join(failed) + ')'}",
            ]
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["offline", "live"], default="offline")
    parser.add_argument("--output-dir", type=Path, default=REPORTS_DIR)
    args = parser.parse_args()
    report = run(args.mode)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / f"agent_eval_{args.mode}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output_dir / f"agent_eval_{args.mode}.md").write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    failed = [r["id"] for r in report["scenarios"] if not r["passed"]]
    if failed:
        print("failed scenarios:", ", ".join(failed))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
