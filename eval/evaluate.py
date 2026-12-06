"""Automated evaluation runner against ground_truth_full.csv (32 cases)."""

from __future__ import annotations

import csv
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.graph import get_compiled_graph

CSV_PATH = BASE_DIR / "ground_truth_full.csv"
RESULTS_JSON_PATH = BASE_DIR / "eval" / "eval_results.json"
REPORT_MD_PATH = BASE_DIR / "eval" / "eval_report.md"


def _check_must_contain(answer_text: str, must_contain_expr: str) -> tuple[bool, list[str]]:
    """Evaluate semicolon-separated AND clauses with pipe-separated OR alternatives."""
    if not must_contain_expr.strip():
        return True, []
    lower_ans = answer_text.lower()
    missing: list[str] = []
    for clause in must_contain_expr.split(";"):
        clause = clause.strip()
        if not clause:
            continue
        alternatives = [alt.strip() for alt in clause.split("|") if alt.strip()]
        if not any(alt.lower() in lower_ans for alt in alternatives):
            missing.append(clause)
    return len(missing) == 0, missing


def _extract_doc_ids(source_str: str) -> list[str]:
    return re.findall(
        r"\b(?:HR-POL-\d+|HR-CIR-\d{4}-\d+|LD-GDE-\d+|LD-CAT-\d{4}|ENG-GDE-\d+|MSA-\d{4}-\d+|CSA-\d{4}-\d+|HSA-\d{4}-\d+)\b",
        source_str,
    )


def _check_citations(
    citations: list[str],
    answer_text: str,
    source_str: str,
    expected_behaviour: str,
) -> bool:
    if expected_behaviour != "answer":
        return True
    expected_ids = _extract_doc_ids(source_str)
    if not expected_ids:
        return True
    combined = " ".join(citations) + " " + answer_text
    return expected_ids[0].lower() in combined.lower()


def _write_reports(results: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(results)
    passed_count = sum(1 for r in results if r["passed"])
    summary = {
        "total": total,
        "passed": passed_count,
        "failed": total - passed_count,
        "pass_rate": round(100.0 * passed_count / total, 1) if total else 0.0,
        "open_passed": sum(1 for r in results if r["set"] == "open" and r["passed"]),
        "open_total": sum(1 for r in results if r["set"] == "open"),
        "held_passed": sum(1 for r in results if r["set"] == "held" and r["passed"]),
        "held_total": sum(1 for r in results if r["set"] == "held"),
        "results": results,
    }
    RESULTS_JSON_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_lines = [
        "# Ask Meridian Ground-Truth Evaluation Report",
        "",
        f"- **Total:** {passed_count}/{total} passed ({summary['pass_rate']}%)",
        f"- **Open set:** {summary['open_passed']}/{summary['open_total']}",
        f"- **Held set:** {summary['held_passed']}/{summary['held_total']}",
        "- **Note:** `E02` expects `general_chat` per `PLAN.md` Milestone 2.",
        "",
        "| ID | Set | Tag | Expected Beh | Actual Beh | Expected Routes | Actual Routes | Loops | Must Contain | Citation | Result |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        md_lines.append(
            f"| {r['id']} | {r['set']} | {r['tag']} | {r['expected_behaviour']} | {r['actual_behaviour']} | "
            f"{'+'.join(r['expected_routes']) or '-'} | {'+'.join(r['actual_routes']) or '-'} | "
            f"{r.get('loop_count', 0)} | "
            f"{'OK' if r['must_contain_ok'] else 'MISS: ' + ','.join(r['missing_terms'])} | "
            f"{'OK' if r['citation_ok'] else 'MISS'} | {'PASS' if r['passed'] else 'FAIL'} |"
        )
    REPORT_MD_PATH.write_text("\n".join(md_lines), encoding="utf-8")
    return summary


def run_evaluation(
    limit_ids: set[str] | None = None,
    resume: bool = False,
    delay_seconds: float = 1.5,
) -> dict[str, Any]:
    """Run all (or filtered) ground truth cases and save JSON + Markdown reports."""
    graph = get_compiled_graph()
    rows: list[dict[str, str]] = []
    with CSV_PATH.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if limit_ids and row["id"] not in limit_ids:
                continue
            rows.append(row)

    results_by_id: dict[str, dict[str, Any]] = {}
    if resume and RESULTS_JSON_PATH.exists():
        prior = json.loads(RESULTS_JSON_PATH.read_text(encoding="utf-8"))
        for item in prior.get("results", []):
            results_by_id[item["id"]] = item

    for idx, row in enumerate(rows, start=1):
        case_id = row["id"]
        if resume and case_id in results_by_id:
            item = results_by_id[case_id]
            print(f"[{idx:02d}/{len(rows)}] {case_id} ({row['tag']}) -> CACHED ({'PASS' if item['passed'] else 'FAIL'})")
            continue

        question = row["question"]
        prev_u = (row.get("previous_user") or "").strip()
        prev_a = (row.get("previous_assistant") or "").strip()
        expected_route_raw = (row.get("expected_route") or "").strip()
        expected_routes = (
            {r.strip() for r in expected_route_raw.split("+") if r.strip()}
            if expected_route_raw
            else set()
        )
        raw_expected_behaviour = (row.get("expected_behaviour") or "").strip()
        expected_behaviour = (
            "general_chat" if case_id == "E02" else raw_expected_behaviour
        )

        thread_id = f"eval-{case_id}-{int(time.time())}"
        config = {"configurable": {"thread_id": thread_id}}

        if prev_u and prev_a:
            graph.update_state(
                config,
                {
                    "messages": [
                        HumanMessage(content=prev_u),
                        AIMessage(content=prev_a),
                    ]
                },
            )

        t0 = time.perf_counter()
        state = graph.invoke({"messages": [HumanMessage(content=question)]}, config=config)
        elapsed_s = round(time.perf_counter() - t0, 2)

        actual_behaviour = state.get("behaviour", "")
        actual_routes = set(state.get("selected_routes", []))
        citations = state.get("citations", [])
        loop_count = int(state.get("loop_count", 0))
        last_msg = state["messages"][-1].content if state.get("messages") else ""
        answer_text = last_msg if isinstance(last_msg, str) else str(last_msg)

        behaviour_ok = actual_behaviour == expected_behaviour
        route_ok = True if not expected_routes else actual_routes == expected_routes
        must_contain_ok, missing_terms = _check_must_contain(
            answer_text, row.get("must_contain", "")
        )
        citation_ok = _check_citations(
            citations, answer_text, row.get("source", ""), expected_behaviour
        )

        passed = behaviour_ok and route_ok and must_contain_ok and citation_ok
        item = {
            "id": case_id,
            "set": row["set"],
            "tag": row["tag"],
            "question": question,
            "expected_behaviour": expected_behaviour,
            "actual_behaviour": actual_behaviour,
            "expected_routes": sorted(expected_routes),
            "actual_routes": sorted(actual_routes),
            "loop_count": loop_count,
            "behaviour_ok": behaviour_ok,
            "route_ok": route_ok,
            "must_contain_ok": must_contain_ok,
            "missing_terms": missing_terms,
            "citation_ok": citation_ok,
            "citations": citations,
            "passed": passed,
            "elapsed_s": elapsed_s,
            "answer_preview": answer_text[:500],
        }
        results_by_id[case_id] = item
        ordered_results = [results_by_id[r["id"]] for r in rows if r["id"] in results_by_id]
        _write_reports(ordered_results)

        status = "PASS" if passed else "FAIL"
        print(
            f"[{idx:02d}/{len(rows)}] {case_id} ({row['tag']}) -> {status} "
            f"[beh={actual_behaviour}/{expected_behaviour}, routes={sorted(actual_routes)}/{sorted(expected_routes)}, loops={loop_count}] "
            f"({elapsed_s}s)"
        )
        if not passed:
            print(f"    missing={missing_terms}, citation_ok={citation_ok}")

        if idx < len(rows) and delay_seconds > 0:
            time.sleep(delay_seconds)

    ordered_results = [results_by_id[r["id"]] for r in rows if r["id"] in results_by_id]
    return _write_reports(ordered_results)


if __name__ == "__main__":
    args = sys.argv[1:]
    resume_flag = "--resume" in args
    cli_ids = {a for a in args if a != "--resume"} or None
    out = run_evaluation(cli_ids, resume=resume_flag)
    print(f"\nSummary: {out['passed']}/{out['total']} passed ({out['pass_rate']}%)")
