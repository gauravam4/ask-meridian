"""Streamlit chat application for Ask Meridian (Milestone 3)."""

from __future__ import annotations

import uuid
from pathlib import Path

import streamlit as st
from langchain_core.messages import HumanMessage

from src.config import ASSETS_DIR, DEFAULT_CHAT_MODEL, get_gemini_api_key
from src.docs_loader import get_corpus_summary
from src.graph import export_graph_image, get_compiled_graph
from src.observability import TokenUsageCallback

st.set_page_config(
    page_title="Ask Meridian — Enterprise Assistant",
    page_icon="🧭",
    layout="wide",
)

BEHAVIOUR_COLORS = {
    "answer": "🟢 Answer",
    "general_chat": "🔵 General Chat",
    "clarify": "🟡 Clarify",
    "handoff": "🟠 Human Handoff",
    "refuse": "🔴 Refused",
}


def _init_session() -> None:
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = f"st-{uuid.uuid4().hex[:10]}"
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "session_usage" not in st.session_state:
        st.session_state.session_usage = {
            "total": 0, "prompt": 0, "completion": 0, "cost": 0.0
        }


def _reset_conversation() -> None:
    st.session_state.thread_id = f"st-{uuid.uuid4().hex[:10]}"
    st.session_state.messages = []


def _render_sidebar() -> str | None:
    selected_sample: str | None = None
    with st.sidebar:
        st.title("🧭 Ask Meridian")
        st.caption(
            "Multi-agent LangGraph assistant over HR, L&D, Engineering, and Vendor Contract documents."
        )

        col1, col2 = st.columns([1, 1])
        with col1:
            if st.button("New Conversation", use_container_width=True, type="primary"):
                _reset_conversation()
                st.rerun()
        with col2:
            st.caption(f"Thread: `{st.session_state.thread_id[-8:]}`")

        # Key status check (never displays the secret)
        try:
            get_gemini_api_key()
            st.success("Gemini API key loaded in memory", icon="🔑")
        except RuntimeError as exc:
            st.error(str(exc), icon="⚠️")

        # Session usage & observability
        from src.observability import DEFAULT_LANGSMITH_PROJECT, configure_langsmith
        u = st.session_state.session_usage
        ls_on = configure_langsmith()
        with st.container(border=True):
            st.markdown("**Session Usage & Observability**")
            c1, c2 = st.columns(2)
            c1.metric("Total Tokens", f"{u['total']:,}")
            c2.metric("Est. Cost (USD)", f"${u['cost']:.6f}")
            st.caption(
                f"Input: {u['prompt']:,} • Output: {u['completion']:,} • "
                f"LangSmith: {'🟢 Active (' + DEFAULT_LANGSMITH_PROJECT + ')' if ls_on else '⚪ off'}"
            )

        st.divider()
        tab_arch, tab_docs, tab_samples = st.tabs(
            ["Graph", "Corpus (11)", "Try Prompts"]
        )

        with tab_arch:
            img_path = ASSETS_DIR / "langgraph_architecture.png"
            if not img_path.exists():
                try:
                    export_graph_image(img_path)
                except Exception as exc:
                    st.warning(f"Could not render graph image: {exc}")
            if img_path.exists():
                st.image(str(img_path), caption="Compiled LangGraph Architecture", use_container_width=True)

        with tab_docs:
            for doc in get_corpus_summary():
                restricted_note = (
                    f" · 🔒 Restricted: {', '.join(doc['restricted_schedules'])}"
                    if doc["restricted_schedules"]
                    else ""
                )
                st.markdown(
                    f"**{doc['doc_id']}** (`{doc['domain']}`)  \n"
                    f"_{doc['title']}_ · {doc['mode']}{restricted_note}"
                )

        with tab_samples:
            samples = [
                "I am grade M1 in a hybrid role. How many days a week can I work from home?",
                "I want to deploy to production. Which course do I need, how long is it, and how do I request the access?",
                "My laptop has died and I am in the Chennai office. What do I do, and how soon does the supplier have to fix or replace it?",
                "I am a contractor placed at Meridian through BrightPath. Does Meridian's leave policy cover me, and how much paid leave do I get?",
                "What monthly rate does Meridian pay BrightPath for a Senior Engineer?",
                "What is the limit?",
            ]
            for s in samples:
                if st.button(s, key=f"sample_{hash(s)}", use_container_width=True):
                    selected_sample = s

    return selected_sample


def _render_assistant_meta(msg: dict) -> None:
    behaviour = msg.get("behaviour", "answer")
    routes = msg.get("routes", [])
    citations = msg.get("citations", [])
    sub_queries = msg.get("sub_queries", {})
    reason = msg.get("routing_reason", "")
    loop_count = int(msg.get("loop_count", 0))
    usage = msg.get("usage") or {}

    badge_parts = [BEHAVIOUR_COLORS.get(behaviour, behaviour)]
    if routes:
        badge_parts.append("Agents: " + ", ".join(f"`{r}`" for r in routes))
    if loop_count > 0:
        badge_parts.append(f"Loop-backs: `{loop_count}`")
    if usage:
        cost = usage.get("estimated_cost_usd")
        badge_parts.append(
            f"Tokens: `{usage.get('total_tokens', 0)}`"
            + (f" · Cost: `${cost:.6f}`" if cost is not None else "")
        )
    st.caption(" · ".join(badge_parts))

    if citations or sub_queries or reason or usage:
        with st.expander("Agent Trace & Citations", expanded=False):
            if reason:
                st.markdown(f"**Orchestrator note:** {reason}")
            if usage:
                st.markdown(
                    f"**Usage:** {usage.get('total_tokens', 0)} total tokens "
                    f"(prompt {usage.get('prompt_tokens', 0)} / completion {usage.get('completion_tokens', 0)}) "
                    f"across {usage.get('llm_calls', 0)} LLM calls · est. cost `${usage.get('estimated_cost_usd', 0):.6f}`"
                )
            if sub_queries:
                st.markdown("**Dispatched sub-queries:**")
                for agent, sq in sub_queries.items():
                    st.markdown(f"- `{agent}`: {sq}")
            if citations:
                st.markdown("**Citations:**")
                for cit in citations:
                    st.markdown(f"- `{cit}`")


def main() -> None:
    _init_session()
    sample_prompt = _render_sidebar()

    st.header("Ask Meridian")
    st.caption(
        "Ask about Meridian HR policies, Learning & Development, Engineering runbooks, or Vendor Contracts."
    )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_assistant_meta(msg)

    user_prompt = st.chat_input(
        "Ask a question (e.g., 'When are production deploys not allowed?')..."
    )
    prompt = sample_prompt or user_prompt

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            graph = get_compiled_graph()
            config = {"configurable": {"thread_id": st.session_state.thread_id}}
            usage_cb = TokenUsageCallback()
            config["callbacks"] = [usage_cb]
            status = st.status("Starting…", expanded=True)
            result = None
            try:
                for step in graph.stream(
                    {"messages": [HumanMessage(content=prompt)]},
                    config=config,
                    stream_mode="updates",
                ):
                    for node_name, _update in step.items():
                        label = {
                            "rephraser": "🧹 Rephrasing your question…",
                            "guardrails": "🛡️ Screening guardrails…",
                            "orchestrator": "🧭 Orchestrator routing…",
                            "general_chat": "💬 General chat…",
                            "hr": "👥 HR specialist…",
                            "learning": "📚 L&D specialist…",
                            "dev": "🛠️ Engineering specialist…",
                            "contracts": "📄 Contracts specialist…",
                            "synthesize": "🧩 Synthesizing answer…",
                        }.get(node_name, f"⚙️ {node_name}…")
                        status.write(label)
                    result = step
                # graph.stream yields per-node updates; reconstruct final state
                snapshot = graph.get_state(config)
                result = snapshot.values
                status.update(label="✅ Done", state="complete", expanded=False)
            except Exception as exc:
                status.update(label="❌ Error", state="error", expanded=True)
                st.error(f"{type(exc).__name__}: {exc}")
                st.session_state.messages.append(
                    {"role": "assistant", "content": f"Sorry, something went wrong: {exc}"}
                )
                st.stop()

            last_msg = result["messages"][-1].content
            answer_text = last_msg if isinstance(last_msg, str) else str(last_msg)
            meta = {
                "role": "assistant",
                "content": answer_text,
                "behaviour": result.get("behaviour", ""),
                "routes": result.get("selected_routes", []),
                "sub_queries": result.get("sub_queries", {}),
                "citations": result.get("citations", []),
                "routing_reason": result.get("routing_reason", ""),
                "loop_count": result.get("loop_count", 0),
                "usage": usage_cb.as_dict(DEFAULT_CHAT_MODEL),
            }

            st.markdown(answer_text)
            _render_assistant_meta(meta)
        st.session_state.messages.append(meta)
        su = st.session_state.session_usage
        uu = meta.get("usage") or {}
        su["total"] += uu.get("total_tokens", 0)
        su["prompt"] += uu.get("prompt_tokens", 0)
        su["completion"] += uu.get("completion_tokens", 0)
        su["cost"] += uu.get("estimated_cost_usd", 0.0)


if __name__ == "__main__":
    main()
