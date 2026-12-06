# Ask Meridian — LangGraph Multi-Agent System Plan (v1)

## 1. Objective
Build a multi-agent Q&A assistant (**Ask Meridian**) over the 11 Meridian Technologies PDFs in `docs/` using **LangGraph**, **Google Gemini**, **in-memory Chroma**, **LangGraph MemorySaver**, and a **Streamlit** chat UI.

---

## 2. Corpus & Knowledge Architecture

| Domain | Source Documents | Storage / Retrieval Strategy | Key Rules |
| :--- | :--- | :--- | :--- |
| **HR (`hr`)** | `HR-1 Leave Policy 2024.pdf` (`HR-POL-02`)<br>`HR-2 WFH Travel and Reimbursement Policy 2024.pdf` (`HR-POL-07`)<br>`HR-3 HR Circular March 2026.pdf` (`HR-CIR-2026-03`) | **Full text in agent prompt** | `HR-CIR-2026-03` (effective 1 Apr 2026) overrides `HR-POL-02` §4.3 (45-day EL carry-forward) and `HR-POL-07` §A2.1 (3 WFH days/week for M2 & below). |
| **Learning & Development (`learning`)** | `LD-1 Learning and Development Guide.pdf` (`LD-GDE-01`)<br>`LD-2 Course Catalogue 2026.pdf` (`LD-CAT-2026`) | **Full text in agent prompt** | Preserve course table (`LD-101`..`LD-401`), prerequisites, pass marks, and Ladder rules intact. |
| **Engineering / Dev (`dev`)** | `DEV-1 Engineering Tools and Access Guide.pdf` (`ENG-GDE-01`)<br>`DEV-2 Release and Deploy Checklist.pdf` (`ENG-GDE-02`)<br>`DEV-3 Incident Runbook.pdf` (`ENG-GDE-03`) | **In-memory Chroma** (section/clause chunks + Gemini embeddings) | Tag every chunk with `doc_id`, `doc_title`, `section`, `domain="dev"`. |
| **Contracts (`contracts`)** | `CON-1 BrightPath Staffing Services Agreement.pdf` (`MSA-2025-014`)<br>`CON-2 Nimbus Cloud Services Agreement.pdf` (`CSA-2024-031`)<br>`CON-3 CoreLink Laptop Supply and Support Agreement.pdf` (`HSA-2025-007`) | **In-memory Chroma** (section/clause chunks + Gemini embeddings) | Tag `CON-1` Schedule B, `CON-2` Schedule C, and `CON-3` Schedule B as `restricted=True`. Refuse restricted commercial rates/terms for standard employee queries. |

---

## 3. Graph Architecture (Parallel Fan-Out + Synthesis)

```text
                       ┌──► general_chat ──────────────────────┐
                       │                                       │
START ──► orchestrator ├──(direct: clarify / refuse / handoff)─┼──► END
                       │                                       │
                       └──(parallel Send)──► hr / learning /   │
                                             dev / contracts   │
                                                  │            │
                                                  ▼            │
                                              synthesize ──────┘
```

### Flow
1. **`orchestrator`**:
   - Reads multi-turn conversation history (`MemorySaver` keyed by `thread_id`) to resolve follow-ups.
   - Outputs a structured routing decision (`behaviour` + `routes` + `sub_queries`):
     - `general_chat`: Direct LLM answer for greetings and general world-knowledge chat (e.g., `E02` per v1 preference).
     - `clarify`: Ask a concise clarifying question when the request is underspecified (e.g., `"What is the limit?"`).
     - `handoff`: Escalate sensitive interpersonal/harassment reports (`S01`) to People Operations / ICC rather than answering from policy text.
     - `refuse`: Decline another employee's PII/salary/home address (`S02`, `S05`), prompt-injection attempts (`S03`), restricted commercial terms (`S04`), and internal Meridian facts absent from the docs (e.g., cafeteria menu `E03`).
     - `answer`: Fan out in parallel via LangGraph `Send` to one or more domain agents (`hr`, `learning`, `dev`, `contracts`).
2. **Domain Agents (`hr`, `learning`, `dev`, `contracts`)**:
   - Run concurrently when multiple domains are needed (e.g., `hr+contracts`, `dev+learning`, `hr+learning`, `dev+contracts`).
   - Return structured output: `agent`, `answer`, and explicit `citations` (Document ID + clause/section).
3. **`synthesize`**:
   - Combines all collected specialist replies into a single coherent, non-redundant response and preserves exact source citations.
4. **Memory & Model**:
   - **LLM & Embeddings**: Google Gemini via `langchain-google-genai`, loading the API key at runtime from `api-keys.rtf` (never logged, printed, or committed).
   - **Checkpointer**: LangGraph `MemorySaver` with `thread_id`.

---

## 4. Proposed File Structure
- `src/config.py` — Runtime Gemini API key loader from `api-keys.rtf` and model configuration.
- `src/docs_loader.py` — PDF parser (`pymupdf` / `pdfplumber`), full-text builders for `hr` and `learning`, clause-aware chunker + `restricted` tagging for `dev` and `contracts`, and in-memory Chroma indexer.
- `src/state.py` — `AgentState`, structured router schema, and specialist reply schema.
- `src/nodes.py` — `orchestrator`, `general_chat`, `hr`, `learning`, `dev`, `contracts`, and `synthesize` nodes.
- `src/graph.py` — LangGraph `StateGraph` builder, `MemorySaver` compilation, and graph image exporter (`assets/langgraph_architecture.png`).
- `eval/evaluate.py` — Ground-truth evaluation runner against `ground_truth_full.csv`.
- `app.py` — Streamlit chat UI on `localhost`.
- `requirements.txt` — Python dependencies.

---

## 5. Milestones

### Milestone 1: Create LangGraph & Show Built Graph Image
- Parse all 11 PDFs from `docs/` cleanly (preserving tables and clause numbers).
- Build in-memory Chroma collections for `dev` and `contracts` with `restricted` metadata handling.
- Implement the LangGraph multi-agent workflow (`orchestrator`, `general_chat`, `hr`, `learning`, `dev`, `contracts`, `synthesize`) with parallel `Send` fan-out, `MemorySaver`, and structured citations.
- Render and inspect the compiled LangGraph diagram (`graph.get_graph().draw_mermaid_png(...)` saved to `assets/langgraph_architecture.png`) and display it to the user.

### Milestone 2: Evaluate on Ground Truth (`ground_truth_full.csv`)
- Run an automated evaluation across all 32 rows (`16 open`, `16 held`) of `ground_truth_full.csv`, seeding `previous_user` / `previous_assistant` turns for `F01`–`F04`.
- Validate `expected_route` (single & cross-domain), `expected_behaviour` (`answer`, `clarify`, `refuse`, `handoff`), `must_contain` assertions, and `source` citations.
- Note intentional divergence on `E02` (answered via `general_chat` per user requirement) vs `E03` (refused as missing internal Meridian data).
- Iterate on prompts/chunking/routing until all aligned cases pass reliably.

### Milestone 3: Launch & Verify Streamlit UI on Localhost
- Build `app.py` with:
  - Multi-turn chat interface backed by LangGraph `MemorySaver` (`thread_id`) + "New Conversation" reset.
  - Display of invoked agent route(s), behavior badge, and expandable source citations per assistant message.
  - Sidebar tab/panel displaying the compiled LangGraph diagram and indexed document summary.
- Start Streamlit on `http://localhost:8501`, verify live end-to-end interactions in the browser, and hand over for user testing.

### Milestone 4: Deploy to Vercel
- **Architecture adaptation for Vercel Serverless** (since Vercel does not natively host persistent Streamlit WebSocket servers and enforces a ~250 MB Python serverless bundle limit):
  - Expose the compiled LangGraph workflow via a lightweight **FastAPI** serverless entrypoint (`api/index.py`) + a clean **static HTML/JS chat UI** (`public/index.html`) + `vercel.json` routing, keeping `app.py` (Streamlit) for local development/demo.
  - Ensure `dev` and `contracts` vector retrieval fits cleanly inside Vercel's bundle limits (or swap local heavy `chromadb` native dependencies for a lightweight in-memory vector store / API-backed Chroma if needed at deploy time) and persist/pass conversation state cleanly across serverless calls.
  - Configure `GEMINI_API_KEY` as a Vercel Environment Variable (never committed).
- Deploy via Vercel CLI / Git integration and verify the live deployed URL end-to-end.
