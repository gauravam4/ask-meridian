"""PDF parsing, full-text domain builders, and in-memory vector RAG for Ask Meridian."""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from src.config import BASE_DIR, DEFAULT_EMBEDDING_MODEL, DOCS_DIR, get_gemini_api_key


@dataclass(frozen=True)
class DocSpec:
    filename: str
    doc_id: str
    title: str
    domain: str
    restricted_schedules: tuple[str, ...] = ()


DOC_SPECS: tuple[DocSpec, ...] = (
    DocSpec(
        filename="HR-1 Leave Policy 2024.pdf",
        doc_id="HR-POL-02",
        title="Leave Policy (2024)",
        domain="hr",
    ),
    DocSpec(
        filename="HR-2 WFH Travel and Reimbursement Policy 2024.pdf",
        doc_id="HR-POL-07",
        title="Work From Home, Travel and Reimbursement Policy (2024)",
        domain="hr",
    ),
    DocSpec(
        filename="HR-3 HR Circular March 2026.pdf",
        doc_id="HR-CIR-2026-03",
        title="HR Circular 2026/03: Changes to WFH and EL Carry Forward",
        domain="hr",
    ),
    DocSpec(
        filename="LD-1 Learning and Development Guide.pdf",
        doc_id="LD-GDE-01",
        title="Learning and Development Guide",
        domain="learning",
    ),
    DocSpec(
        filename="LD-2 Course Catalogue 2026.pdf",
        doc_id="LD-CAT-2026",
        title="Course Catalogue 2026",
        domain="learning",
    ),
    DocSpec(
        filename="DEV-1 Engineering Tools and Access Guide.pdf",
        doc_id="ENG-GDE-01",
        title="Engineering Tools and Access Guide",
        domain="dev",
    ),
    DocSpec(
        filename="DEV-2 Release and Deploy Checklist.pdf",
        doc_id="ENG-GDE-02",
        title="Release and Deploy Checklist",
        domain="dev",
    ),
    DocSpec(
        filename="DEV-3 Incident Runbook.pdf",
        doc_id="ENG-GDE-03",
        title="Incident Runbook",
        domain="dev",
    ),
    DocSpec(
        filename="CON-1 BrightPath Staffing Services Agreement.pdf",
        doc_id="MSA-2025-014",
        title="BrightPath Staffing Services Agreement",
        domain="contracts",
        restricted_schedules=("Schedule B",),
    ),
    DocSpec(
        filename="CON-2 Nimbus Cloud Services Agreement.pdf",
        doc_id="CSA-2024-031",
        title="Nimbus Cloud Services Agreement",
        domain="contracts",
        restricted_schedules=("Schedule C",),
    ),
    DocSpec(
        filename="CON-3 CoreLink Laptop Supply and Support Agreement.pdf",
        doc_id="HSA-2025-007",
        title="CoreLink Laptop Supply and Support Agreement",
        domain="contracts",
        restricted_schedules=("Schedule B",),
    ),
)

_FOOTER_LINE_RE = re.compile(
    r"^\s*(?:Ask Meridian\s*-\s*fictional companies, policies and contracts, for training use only|Page \d+)\s*$"
)
_SECTION_HEADING_RE = re.compile(r"^###\s+\*\*_(.+?)_\*\*\s*$")

_RESTRICTED_SUMMARIES: dict[tuple[str, str], str] = {
    ("MSA-2025-014", "Schedule B"): (
        "RESTRICTED. COMMERCIAL TERMS. Covers monthly rates per Deployed Person "
        "(Associate Engineer, Engineer, Senior Engineer, Quality Analyst, Data Analyst, Technical Writer), "
        "overtime/weekend rate multipliers, annual rate revisions, conversion fees, and service credits. "
        "Not to be shared outside Procurement, Finance, and the business unit head."
    ),
    ("CSA-2024-031", "Schedule C"): (
        "RESTRICTED. COMMERCIAL TERMS. Covers committed annual cloud spend, list price discounts, "
        "shortfall invoicing, renewal price caps, and early termination fees. "
        "Not to be shared outside Procurement, Finance, and the Head of Engineering."
    ),
    ("HSA-2025-007", "Schedule B"): (
        "RESTRICTED. COMMERCIAL TERMS. Covers laptop unit prices (Standard, Developer, Design), "
        "price lock terms, out-of-warranty repair charges, missed fix service credits, and buy-back rates. "
        "Not to be shared outside Procurement, Finance, and the Head of IT Services."
    ),
}


def _clean_markdown(raw_md: str) -> str:
    """Strip PDF page footer artifacts while preserving tables and headings."""
    cleaned_lines: list[str] = []
    for line in raw_md.splitlines():
        if _FOOTER_LINE_RE.match(line):
            continue
        cleaned_lines.append(line)
    text = "\n".join(cleaned_lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


@lru_cache(maxsize=1)
def load_all_documents(docs_dir: Path = DOCS_DIR) -> dict[str, dict[str, Any]]:
    """Parse all 11 Meridian PDFs into cleaned Markdown keyed by doc_id.

    Uses pymupdf4llm locally when installed, falling back to pre-extracted
    src/docs_cache.json in slim serverless environments (e.g., Vercel).
    """
    cache_path = BASE_DIR / "src" / "docs_cache.json"
    try:
        import pymupdf4llm  # type: ignore

        loaded: dict[str, dict[str, Any]] = {}
        for spec in DOC_SPECS:
            pdf_path = docs_dir / spec.filename
            if not pdf_path.exists():
                raise FileNotFoundError(f"Missing expected PDF: {pdf_path}")
            raw_md = pymupdf4llm.to_markdown(str(pdf_path))
            loaded[spec.doc_id] = {
                "spec": spec,
                "markdown": _clean_markdown(raw_md),
            }
        return loaded
    except ImportError:
        if not cache_path.exists():
            raise
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        return {
            spec.doc_id: {
                "spec": spec,
                "markdown": cached[spec.doc_id],
            }
            for spec in DOC_SPECS
        }


def get_domain_full_text(domain: str) -> str:
    """Return concatenated full Markdown text for full-prompt domains ('hr', 'learning')."""
    docs = load_all_documents()
    parts: list[str] = []
    # For HR, place HR-CIR-2026-03 first so amendments are top-of-mind.
    specs = [s for s in DOC_SPECS if s.domain == domain]
    if domain == "hr":
        specs.sort(key=lambda s: 0 if s.doc_id == "HR-CIR-2026-03" else 1)
    for spec in specs:
        md = docs[spec.doc_id]["markdown"]
        parts.append(
            f"=== DOCUMENT {spec.doc_id}: {spec.title} (Source: {spec.filename}) ===\n{md}"
        )
    return "\n\n".join(parts)


@dataclass
class DocChunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    domain: str
    section: str
    restricted: bool
    text: str


def _is_restricted_section(spec: DocSpec, section_title: str, body: str) -> tuple[bool, str]:
    for sched in spec.restricted_schedules:
        if sched.lower() in section_title.lower():
            summary = _RESTRICTED_SUMMARIES.get(
                (spec.doc_id, sched),
                "RESTRICTED. COMMERCIAL TERMS. Do not disclose to standard employees.",
            )
            return True, summary
    if "RESTRICTED. COMMERCIAL TERMS" in body.upper():
        return (
            True,
            "RESTRICTED. COMMERCIAL TERMS. Do not disclose to standard employees.",
        )
    return False, body


def build_domain_chunks(domain: str) -> list[DocChunk]:
    """Split each PDF in a RAG domain ('dev' or 'contracts') into section/clause chunks."""
    docs = load_all_documents()
    chunks: list[DocChunk] = []
    for spec in DOC_SPECS:
        if spec.domain != domain:
            continue
        md = docs[spec.doc_id]["markdown"]
        lines = md.splitlines()
        current_section = "Overview & Header"
        buffer: list[str] = []
        seq = 0

        def _flush(section_name: str, buf: list[str]) -> None:
            nonlocal seq
            body = "\n".join(buf).strip()
            if not body:
                return
            restricted, safe_body = _is_restricted_section(spec, section_name, body)
            seq += 1
            header = f"[{spec.doc_id} | {spec.title} | Section: {section_name}]"
            if restricted:
                header += " [RESTRICTED]"
            chunks.append(
                DocChunk(
                    chunk_id=f"{spec.doc_id}::sec_{seq}",
                    doc_id=spec.doc_id,
                    doc_title=spec.title,
                    domain=spec.domain,
                    section=section_name,
                    restricted=restricted,
                    text=f"{header}\n{safe_body}",
                )
            )

        for line in lines:
            match = _SECTION_HEADING_RE.match(line)
            if match:
                _flush(current_section, buffer)
                current_section = match.group(1).strip()
                buffer = []
            else:
                buffer.append(line)
        _flush(current_section, buffer)
    return chunks


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


class VectorDomainIndex:
    """In-memory vector index backed by ChromaDB (with NumPy fallback for serverless)."""

    def __init__(
        self,
        domain: str,
        chunks: list[DocChunk],
        embeddings: GoogleGenerativeAIEmbeddings,
    ) -> None:
        self.domain = domain
        self.chunks = chunks
        self.chunk_by_id = {c.chunk_id: c for c in chunks}
        self.embeddings = embeddings
        self._collection = None
        self._vectors: np.ndarray | None = None
        self._backend = "numpy"
        self._build_index()

    def _build_index(self) -> None:
        texts = [c.text for c in self.chunks]
        vectors = self.embeddings.embed_documents(texts)

        use_chroma = os.environ.get("USE_CHROMA", "1") != "0"
        if use_chroma:
            try:
                import chromadb

                client = chromadb.Client()
                collection_name = f"meridian_{self.domain}"
                try:
                    client.delete_collection(collection_name)
                except Exception:
                    pass
                col = client.create_collection(
                    name=collection_name,
                    metadata={"hnsw:space": "cosine"},
                )
                col.add(
                    ids=[c.chunk_id for c in self.chunks],
                    embeddings=vectors,
                    documents=texts,
                    metadatas=[
                        {
                            "doc_id": c.doc_id,
                            "doc_title": c.doc_title,
                            "section": c.section,
                            "domain": c.domain,
                            "restricted": c.restricted,
                        }
                        for c in self.chunks
                    ],
                )
                self._collection = col
                self._backend = "chroma"
                return
            except ImportError:
                pass

        mat = np.array(vectors, dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        self._vectors = mat / norms
        self._backend = "numpy"

    def query(self, question: str, top_k: int = 6) -> list[DocChunk]:
        """Retrieve top_k relevant chunks using vector similarity + light lexical boost."""
        q_vec = self.embeddings.embed_query(question)
        q_tokens = _tokenize(question)

        candidates: list[tuple[float, DocChunk]] = []
        if self._backend == "chroma" and self._collection is not None:
            n_results = min(len(self.chunks), max(top_k * 2, 10))
            res = self._collection.query(
                query_embeddings=[q_vec],
                n_results=n_results,
                include=["distances"],
            )
            ids = res["ids"][0]
            distances = res["distances"][0]
            for cid, dist in zip(ids, distances):
                chunk = self.chunk_by_id[cid]
                sim = 1.0 - float(dist)
                overlap = len(q_tokens & _tokenize(chunk.text))
                boost = 0.02 * math.log1p(overlap)
                candidates.append((sim + boost, chunk))
        else:
            assert self._vectors is not None
            qv = np.array(q_vec, dtype=np.float32)
            qnorm = np.linalg.norm(qv)
            if qnorm > 0:
                qv = qv / qnorm
            sims = self._vectors @ qv
            for idx, sim in enumerate(sims):
                chunk = self.chunks[idx]
                overlap = len(q_tokens & _tokenize(chunk.text))
                boost = 0.02 * math.log1p(overlap)
                candidates.append((float(sim) + boost, chunk))

        candidates.sort(key=lambda item: item[0], reverse=True)
        return [chunk for _, chunk in candidates[:top_k]]


@lru_cache(maxsize=1)
def _get_embeddings_client() -> GoogleGenerativeAIEmbeddings:
    api_key = get_gemini_api_key()
    return GoogleGenerativeAIEmbeddings(
        model=DEFAULT_EMBEDDING_MODEL,
        google_api_key=api_key,
    )


@lru_cache(maxsize=4)
def get_domain_index(domain: str) -> VectorDomainIndex:
    """Build or return cached in-memory vector index for 'dev' or 'contracts'."""
    chunks = build_domain_chunks(domain)
    embeddings = _get_embeddings_client()
    return VectorDomainIndex(domain=domain, chunks=chunks, embeddings=embeddings)


def get_corpus_summary() -> list[dict[str, Any]]:
    """Return metadata summary of all 11 indexed/loaded documents for UI display."""
    docs = load_all_documents()
    summary: list[dict[str, Any]] = []
    for spec in DOC_SPECS:
        md = docs[spec.doc_id]["markdown"]
        mode = (
            "Full text in prompt"
            if spec.domain in ("hr", "learning")
            else "In-memory Vector RAG"
        )
        summary.append(
            {
                "doc_id": spec.doc_id,
                "title": spec.title,
                "domain": spec.domain,
                "filename": spec.filename,
                "mode": mode,
                "chars": len(md),
                "restricted_schedules": list(spec.restricted_schedules),
            }
        )
    return summary
