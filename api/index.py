"""FastAPI serverless entrypoint for Ask Meridian on Vercel (Milestone 4)."""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path
from typing import Literal

# Force lightweight NumPy vector index inside Vercel serverless (<250 MB bundle limit)
os.environ.setdefault("USE_CHROMA", "0")

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel, Field

from src.config import DEFAULT_CHAT_MODEL, get_gemini_api_key
from src.docs_loader import get_corpus_summary
from src.graph import get_compiled_graph
from src.observability import DEFAULT_LANGSMITH_PROJECT, TokenUsageCallback, configure_langsmith

app = FastAPI(title="Ask Meridian API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class HistoryTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    thread_id: str | None = None
    history: list[HistoryTurn] = Field(default_factory=list)


class ChatResponse(BaseModel):
    thread_id: str
    answer: str
    behaviour: str
    routes: list[str]
    sub_queries: dict[str, str]
    citations: list[str]
    routing_reason: str
    loop_count: int
    usage: dict = Field(default_factory=dict)


@app.get("/health")
def health() -> dict:
    key_ok = False
    try:
        key_ok = bool(get_gemini_api_key())
    except RuntimeError:
        key_ok = False
    return {
        "status": "ok",
        "key_configured": key_ok,
        "docs_count": len(get_corpus_summary()),
        "langsmith": {
            "tracing_enabled": configure_langsmith(),
            "project": DEFAULT_LANGSMITH_PROJECT,
        },
    }


@app.get("/corpus")
def corpus() -> dict:
    return {"documents": get_corpus_summary()}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    thread_id = (req.thread_id or "").strip() or f"web-{uuid.uuid4().hex[:10]}"
    graph = get_compiled_graph()
    config = {"configurable": {"thread_id": thread_id}}

    # Seed history on cold serverless instances so MemorySaver preserves multi-turn context
    try:
        snapshot = graph.get_state(config)
        existing_msgs = snapshot.values.get("messages", []) if snapshot and snapshot.values else []
    except Exception:
        existing_msgs = []

    if not existing_msgs and req.history:
        seed_msgs = [
            HumanMessage(content=t.content)
            if t.role == "user"
            else AIMessage(content=t.content)
            for t in req.history
        ]
        graph.update_state(config, {"messages": seed_msgs})

    try:
        usage_cb = TokenUsageCallback()
        config["callbacks"] = [usage_cb]
        result = graph.invoke(
            {"messages": [HumanMessage(content=req.message.strip())]},
            config=config,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM execution error: {type(exc).__name__}") from exc

    last_msg = result["messages"][-1].content if result.get("messages") else ""
    answer_text = last_msg if isinstance(last_msg, str) else str(last_msg)

    return ChatResponse(
        thread_id=thread_id,
        answer=answer_text,
        behaviour=result.get("behaviour", "answer"),
        routes=list(result.get("selected_routes", [])),
        sub_queries=dict(result.get("sub_queries", {})),
        citations=list(result.get("citations", [])),
        routing_reason=result.get("routing_reason", ""),
        loop_count=int(result.get("loop_count", 0)),
        usage=usage_cb.as_dict(DEFAULT_CHAT_MODEL),
    )


@app.get("/")
def serve_index():
    index_path = BASE_DIR / "public" / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return {"message": "Ask Meridian API is running."}
