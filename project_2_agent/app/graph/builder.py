from langgraph.graph import END, START, StateGraph

from common.config import Settings
from common.llm import LLM
from project_2_agent.app.core.state import make_state_schema
from project_2_agent.app.graph.nodes import (
    AgentNodes,
    build_tools,
    route_after_understand,
    route_after_validate,
)

TOOL_NODES = ["planner", "explainer", "quiz", "evaluator"]


def build_graph(llm: LLM, settings: Settings, checkpointer):
    state_schema = make_state_schema(settings.agent_max_messages, settings.agent_max_message_chars)
    nodes = AgentNodes(llm, build_tools(llm), settings)
    graph = StateGraph(state_schema)
    graph.add_node("understand", nodes.understand)
    graph.add_node("clarify", nodes.clarify)
    graph.add_node("chitchat", nodes.chitchat)
    graph.add_node("planner", nodes.planner)
    graph.add_node("explainer", nodes.explainer)
    graph.add_node("quiz", nodes.quiz)
    graph.add_node("evaluator", nodes.evaluator)
    graph.add_node("validate", nodes.validate)
    graph.add_node("handle_error", nodes.handle_error)
    graph.add_node("respond", nodes.respond)

    graph.add_edge(START, "understand")
    graph.add_conditional_edges(
        "understand",
        route_after_understand(settings.agent_max_steps),
        {name: name for name in TOOL_NODES + ["clarify", "chitchat", "handle_error"]},
    )
    for name in TOOL_NODES:
        graph.add_edge(name, "validate")
    graph.add_conditional_edges(
        "validate",
        route_after_validate(settings.agent_max_steps),
        {name: name for name in TOOL_NODES + ["handle_error", "respond"]},
    )
    graph.add_edge("clarify", "respond")
    graph.add_edge("chitchat", "respond")
    graph.add_edge("handle_error", "respond")
    graph.add_edge("respond", END)
    return graph.compile(checkpointer=checkpointer)
