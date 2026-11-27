from project_2_agent.app.evaluation.runner import render_markdown, run


def test_offline_agent_scenarios_all_pass():
    report = run("offline")
    failed = [s["id"] for s in report["scenarios"] if not s["passed"]]
    assert failed == []
    assert len(report["scenarios"]) >= 3
    categories = {s["category"] for s in report["scenarios"]}
    assert {"successful_tool_selection", "multi_step_workflow", "ambiguous_request", "tool_failure"} <= categories
    assert "Agent Evaluation Report" in render_markdown(report)
