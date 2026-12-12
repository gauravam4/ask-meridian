"""LangGraph workflow builder, MemorySaver compilation, and architecture exporter."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from src.config import ASSETS_DIR
from src.nodes import (
    MAX_LOOP_BACKS,
    contracts_node,
    dev_node,
    general_chat_node,
    guardrails_node,
    hr_node,
    learning_node,
    orchestrator_node,
    rephraser_node,
    synthesize_node,
)
from src.observability import configure_langsmith
from src.state import AgentState

# Enable LangSmith tracing (best-effort; no-op if key missing).
configure_langsmith()


def _route_from_orchestrator(state: AgentState) -> str | list[Send]:
    behaviour = state.get("behaviour", "clarify")
    if behaviour == "general_chat":
        return "general_chat"
    if behaviour in ("clarify", "refuse", "handoff"):
        return END
    routes = state.get("selected_routes", [])
    if not routes:
        return END
    return [
        Send(
            route,
            {
                "messages": state["messages"],
                "behaviour": behaviour,
                "selected_routes": routes,
                "sub_queries": state.get("sub_queries", {}),
                "agent_replies": [],
                "citations": [],
                "rephrased_query": state.get("rephrased_query", ""),
                "routing_reason": state.get("routing_reason", ""),
                "last_human_msg_id": state.get("last_human_msg_id", ""),
                "visited_routes": state.get("visited_routes", []),
                "loop_count": state.get("loop_count", 0),
                "needs_loop_back": False,
                "synthesis_feedback": "",
            },
        )
        for route in routes
    ]


def _route_from_guardrails(state: AgentState) -> str:
    behaviour = state.get("behaviour", "answer")
    if behaviour in ("refuse", "handoff"):
        return END
    return "orchestrator"


def _route_from_synthesize(state: AgentState) -> str:
    if (
        state.get("needs_loop_back", False)
        and int(state.get("loop_count", 0)) <= MAX_LOOP_BACKS
    ):
        return "orchestrator"
    return END


def build_graph(checkpointer: MemorySaver | None = None):
    """Build and compile the Ask Meridian LangGraph StateGraph."""
    builder = StateGraph(AgentState)

    builder.add_node("rephraser", rephraser_node)
    builder.add_node("guardrails", guardrails_node)
    builder.add_node("orchestrator", orchestrator_node)
    builder.add_node("general_chat", general_chat_node)
    builder.add_node("hr", hr_node)
    builder.add_node("learning", learning_node)
    builder.add_node("dev", dev_node)
    builder.add_node("contracts", contracts_node)
    builder.add_node("synthesize", synthesize_node)

    builder.add_edge(START, "rephraser")
    builder.add_edge("rephraser", "guardrails")
    builder.add_conditional_edges(
        "guardrails",
        _route_from_guardrails,
        {
            "orchestrator": "orchestrator",
            END: END,
        },
    )
    builder.add_conditional_edges(
        "orchestrator",
        _route_from_orchestrator,
        {
            "general_chat": "general_chat",
            "hr": "hr",
            "learning": "learning",
            "dev": "dev",
            "contracts": "contracts",
            END: END,
        },
    )

    builder.add_edge("general_chat", END)
    builder.add_edge("hr", "synthesize")
    builder.add_edge("learning", "synthesize")
    builder.add_edge("dev", "synthesize")
    builder.add_edge("contracts", "synthesize")
    builder.add_conditional_edges(
        "synthesize",
        _route_from_synthesize,
        {
            "orchestrator": "orchestrator",
            END: END,
        },
    )

    return builder.compile(checkpointer=checkpointer or MemorySaver())


@lru_cache(maxsize=1)
def get_compiled_graph():
    """Return a singleton compiled graph with MemorySaver."""
    return build_graph(MemorySaver())


def export_graph_image(
    output_path: Path = ASSETS_DIR / "langgraph_architecture.png",
) -> Path:
    """Render and save the compiled LangGraph architecture diagram as PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    graph = get_compiled_graph()
    png_bytes = graph.get_graph().draw_mermaid_png()
    output_path.write_bytes(png_bytes)
    return output_path
