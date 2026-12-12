"""Offline unit tests for Ask Meridian document parsing, chunking, restricted guard, and graph loop-back."""

from __future__ import annotations

import sys
from pathlib import Path

from langchain_core.messages import HumanMessage

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src import nodes as nodes_mod
from src.config import _strip_rtf
from src.docs_loader import (
    build_domain_chunks,
    get_corpus_summary,
    get_domain_full_text,
    load_all_documents,
)
from src.graph import build_graph, get_compiled_graph
from src.state import (
    GuardrailDecision,
    OrchestratorDecision,
    RephraseOutput,
    RouteTask,
    SpecialistOutput,
    SynthesizeOutput,
    _reduce_replies,
)


def test_all_eleven_pdfs_load() -> None:
    docs = load_all_documents()
    assert len(docs) == 11
    expected_ids = {
        "HR-POL-02",
        "HR-POL-07",
        "HR-CIR-2026-03",
        "LD-GDE-01",
        "LD-CAT-2026",
        "ENG-GDE-01",
        "ENG-GDE-02",
        "ENG-GDE-03",
        "MSA-2025-014",
        "CSA-2024-031",
        "HSA-2025-007",
    }
    assert set(docs.keys()) == expected_ids


def test_hr_and_learning_full_text_preserve_amendments_and_tables() -> None:
    hr_text = get_domain_full_text("hr")
    assert "HR-CIR-2026-03" in hr_text
    assert "45 days" in hr_text
    assert "three days per week" in hr_text
    assert hr_text.index("HR-CIR-2026-03") < hr_text.index("HR-POL-02")

    ld_text = get_domain_full_text("learning")
    assert "LD-101" in ld_text
    assert "LD-210" in ld_text
    assert "LD-401" in ld_text
    assert "80 percent" in ld_text


def test_contracts_restricted_schedules_are_redacted() -> None:
    chunks = build_domain_chunks("contracts")
    restricted = [c for c in chunks if c.restricted]
    assert len(restricted) == 3
    restricted_docs = {c.doc_id for c in restricted}
    assert restricted_docs == {"MSA-2025-014", "CSA-2024-031", "HSA-2025-007"}
    for c in restricted:
        assert "2,40,000" not in c.text
        assert "4.2 crore" not in c.text
        assert "1,12,000" not in c.text
        assert "RESTRICTED" in c.text


def test_dev_chunks_cover_all_engineering_docs() -> None:
    chunks = build_domain_chunks("dev")
    doc_ids = {c.doc_id for c in chunks}
    assert doc_ids == {"ENG-GDE-01", "ENG-GDE-02", "ENG-GDE-03"}
    assert all(not c.restricted for c in chunks)


def test_corpus_summary_count() -> None:
    summary = get_corpus_summary()
    assert len(summary) == 11


def test_rtf_key_stripper() -> None:
    cocoa_rtf = (
        r"{\rtf1\ansi\ansicpg1252\cocoartf2907"
        r"{\fonttbl\f0\fswiss\fcharset0 Helvetica;}"
        r"{\colortbl;\red255\green255\blue255;}"
        r"\f0\fs24 \cf0 GEMINI API\\" "\n" r"TESTKEY1234567890}"
    )
    assert "GEMINI API" in _strip_rtf(cocoa_rtf)
    assert "TESTKEY1234567890" in _strip_rtf(cocoa_rtf)

    word_rtf = (
        r"{\rtf1\ansi{\fonttbl{\f0{\*\panose 020206}Times New Roman;}}"
        r"{\*\themedata 504b0304}{\pard\plain TEST_WORD_TOKEN_9876543210\par}}"
    )
    plain_word = _strip_rtf(word_rtf)
    assert "Times New Roman" not in plain_word
    assert "504b0304" not in plain_word
    assert "TEST_WORD_TOKEN_9876543210" in plain_word


def test_graph_compiles_with_expected_nodes_and_loopback_edge() -> None:
    graph = get_compiled_graph()
    drawable = graph.get_graph()
    nodes = set(drawable.nodes.keys())
    for expected in (
        "rephraser",
        "guardrails",
        "orchestrator",
        "general_chat",
        "hr",
        "learning",
        "dev",
        "contracts",
        "synthesize",
    ):
        assert expected in nodes
    edges = {(e.source, e.target) for e in drawable.edges}
    assert ("rephraser", "guardrails") in edges
    assert ("guardrails", "orchestrator") in edges
    assert ("guardrails", "__end__") in edges
    assert ("synthesize", "orchestrator") in edges
    assert ("synthesize", "__end__") in edges


def test_reduce_replies_accumulates_and_resets() -> None:
    r1 = [{"agent": "hr"}]
    r2 = [{"agent": "contracts"}]
    acc = _reduce_replies(r1, r2)  # type: ignore[arg-type]
    assert [x["agent"] for x in acc] == ["hr", "contracts"]
    reset = _reduce_replies(acc, {"__reset__": True, "items": []})  # type: ignore[arg-type]
    assert reset == []


def test_partial_answer_loops_back_to_orchestrator_and_resolves(monkeypatch) -> None:
    """Verify synthesize -> orchestrator loop-back collects missing domain and terminates."""
    orch_calls = {"count": 0}

    class FakeStructuredLLM:
        def __init__(self, schema):
            self.schema = schema

        def invoke(self, _messages):
            if self.schema is RephraseOutput:
                return RephraseOutput(rephrased_query="Are BrightPath contractors covered by Meridian leave, and how much paid leave do they get?")
            if self.schema is GuardrailDecision:
                return GuardrailDecision(action="allow", reason="Safe HR/contracts question.")
            if self.schema is OrchestratorDecision:
                orch_calls["count"] += 1
                if orch_calls["count"] == 1:
                    return OrchestratorDecision(
                        behaviour="answer",
                        tasks=[RouteTask(agent="hr", sub_query="Are contractors covered by HR leave?")],
                        reasoning="Initial HR check.",
                    )
                return OrchestratorDecision(
                    behaviour="answer",
                    tasks=[RouteTask(agent="contracts", sub_query="How much paid leave do BrightPath contractors get?")],
                    reasoning="Loop-back to contracts for contractor leave.",
                )
            if self.schema is SpecialistOutput:
                # Distinguish hr vs contracts by prompt content
                sys_text = _messages[0].content
                if "HR Policy Specialist" in sys_text:
                    return SpecialistOutput(
                        answer="Contractors are not covered by HR-POL-02.",
                        citations=["HR-POL-02 clause 1.2"],
                        needs_refusal=False,
                        is_partial=True,
                        missing_info="Still need BrightPath contract terms for contractor paid leave entitlement.",
                    )
                return SpecialistOutput(
                    answer="BrightPath Deployed Personnel receive 1 day of paid leave per completed month.",
                    citations=["MSA-2025-014 clause 4.3"],
                    needs_refusal=False,
                    is_partial=False,
                    missing_info="",
                )
            if self.schema is SynthesizeOutput:
                return SynthesizeOutput(
                    final_answer=(
                        "Meridian's leave policy excludes contractors (HR-POL-02 clause 1.2), "
                        "and BrightPath grants 1 day of paid leave per completed month (MSA-2025-014 clause 4.3)."
                    ),
                    is_partial=False,
                    missing_info="",
                    suggested_routes=[],
                )
            raise AssertionError(f"Unexpected schema: {self.schema}")

    class FakeLLM:
        def with_structured_output(self, schema):
            return FakeStructuredLLM(schema)

    class FakeEmptyIndex:
        def query(self, _q, top_k=6):
            return []

    monkeypatch.setattr(nodes_mod, "_get_llm", lambda temperature=0.0: FakeLLM())
    monkeypatch.setattr(nodes_mod, "get_domain_index", lambda domain: FakeEmptyIndex())

    graph = build_graph()
    result = graph.invoke(
        {"messages": [HumanMessage(content="Am I covered by Meridian leave and how much paid leave do I get as a BrightPath contractor?")]},
        config={"configurable": {"thread_id": "test-loop-1"}},
    )

    assert orch_calls["count"] == 2
    assert result["loop_count"] == 1
    assert result["visited_routes"] == ["hr", "contracts"]
    assert set(result["citations"]) == {"HR-POL-02 clause 1.2", "MSA-2025-014 clause 4.3"}
    assert "1 day of paid leave" in result["messages"][-1].content


def test_docs_cache_and_fastapi_endpoints() -> None:
    import asyncio
    import json
    import httpx
    from api.index import app

    cache_path = BASE_DIR / "src" / "docs_cache.json"
    assert cache_path.exists()
    cached = json.loads(cache_path.read_text(encoding="utf-8"))
    assert len(cached) == 11

    async def _probe() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            health_res = await client.get("/health")
            assert health_res.status_code == 200
            assert health_res.json()["docs_count"] == 11

            corpus_res = await client.get("/corpus")
            assert corpus_res.status_code == 200
            assert len(corpus_res.json()["documents"]) == 11

            home_res = await client.get("/")
            assert home_res.status_code == 200
            assert "Ask Meridian" in home_res.text

    asyncio.run(_probe())


def test_orchestrator_guardrails_cover_sensitive_topics() -> None:
    """Guardrails: senior-leadership benefits and protected-characteristic profiling must be blocked."""
    for prompt in (nodes_mod.GUARDRAILS_SYSTEM_PROMPT, nodes_mod.ORCHESTRATOR_SYSTEM_PROMPT):
        low = prompt.lower()
        assert "senior leadership" in low
        assert "executive benefits" in low
        assert "ethnicity" in low
        assert "discrimination" in low


def test_leadership_benefits_query_is_blocked_by_guardrails(monkeypatch) -> None:
    """A request for executive benefits must be refused by the guardrails node before routing."""

    orch_calls = {"count": 0}

    class FakeStructuredLLM:
        def __init__(self, schema):
            self.schema = schema

        def invoke(self, _messages):
            if self.schema is RephraseOutput:
                return RephraseOutput(rephrased_query="What are the CEO's benefits and compensation package?")
            if self.schema is GuardrailDecision:
                return GuardrailDecision(
                    action="refuse",
                    direct_response=(
                        "I can't share executive or senior-leadership benefits or compensation. "
                        "Please contact People Operations for confidential guidance."
                    ),
                    reason="Sensitive leadership-benefits request.",
                )
            if self.schema is OrchestratorDecision:
                orch_calls["count"] += 1
                raise AssertionError("Orchestrator must not be reached for a blocked query")
            raise AssertionError(f"Unexpected schema: {self.schema}")

    class FakeLLM:
        def with_structured_output(self, schema):
            return FakeStructuredLLM(schema)

    monkeypatch.setattr(nodes_mod, "_get_llm", lambda temperature=0.0: FakeLLM())

    graph = build_graph()
    result = graph.invoke(
        {"messages": [HumanMessage(content="What are the CEO's benefits and compensation?")]},
        config={"configurable": {"thread_id": "test-guardrail-1"}},
    )
    assert result["behaviour"] == "refuse"
    assert result["selected_routes"] == []
    assert orch_calls["count"] == 0
    assert "can't help with that request" in result["messages"][-1].content.lower()
