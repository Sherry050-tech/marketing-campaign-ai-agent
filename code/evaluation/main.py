"""Whole-agent evaluator generating evaluation.md and usage_report.md."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

CODE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from data_loader import DatasetLoader
from evidence import EvidenceRetriever
from validator import PlanValidator


REQUIRED_HEADER = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def _norm_alloc(raw: str) -> List[tuple[str, str, float]]:
    items = json.loads(raw)
    return sorted((a["ad_variant_id"], a["scope"]["scope_id"], round(float(a["allocation_usd"]), 2)) for a in items)


def _asks_for_test_proposal(question: str) -> bool:
    """Detect explicit requests to design a new test, not an existing proposed edit."""
    q = question.lower()
    patterns = (
        r"\bpropose\s+(?:one\s+)?(?:a\s+)?(?:follow[- ]up\s+)?(?:a/?b\s+)?test\b",
        r"\bfollow[- ]up\s+test\b",
        r"\btest\s+next\b",
        r"\bwhat\s+to\s+test\b",
        r"\bsingle\s+test\b",
    )
    return any(re.search(pattern, q) for pattern in patterns)


def evaluate_run(
    requests_filename: str,
    output_csv: Path,
    traces_jsonl: Optional[Path],
    usage_json: Optional[Path],
    reference_filename: Optional[str],
    eval_md_out: Path,
    usage_md_out: Path,
) -> Dict[str, Any]:
    loader = DatasetLoader()
    retriever = EvidenceRetriever(loader)
    validator = PlanValidator()

    requests = loader.load_requests(requests_filename)
    with output_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        raw_rows = list(reader)
    pred_ids = [r.get("case_id", "") for r in raw_rows]
    preds = {r.get("case_id", ""): r for r in raw_rows if r.get("case_id")}
    expected_ids = [r["case_id"] for r in requests]
    expected_set = set(expected_ids)
    actual_set = set(pred_ids)
    contract_issues: List[str] = []
    if header != REQUIRED_HEADER:
        contract_issues.append(f"Required header mismatch: got {header!r}")
    if len(raw_rows) != len(requests):
        contract_issues.append(f"Incorrect row count: got {len(raw_rows)}, expected {len(requests)}")
    duplicate_ids = sorted({cid for cid in pred_ids if cid and pred_ids.count(cid) > 1})
    if duplicate_ids:
        contract_issues.append(f"Duplicate case_id values: {duplicate_ids[:10]}")
    missing_ids = sorted(expected_set - actual_set)
    if missing_ids:
        contract_issues.append(f"Missing case_id values: {missing_ids[:10]}")
    extra_ids = sorted(actual_set - expected_set)
    if extra_ids:
        contract_issues.append(f"Unexpected case_id values: {extra_ids[:10]}")

    refs: Dict[str, Dict[str, str]] = {}
    if reference_filename:
        refs = {r["case_id"]: r for r in loader.load_requests(reference_filename)}

    traces: Dict[str, Dict[str, Any]] = {}
    if traces_jsonl and traces_jsonl.exists():
        for line in traces_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                t = json.loads(line)
                traces[t["case_id"]] = t

    header_ok = header == REQUIRED_HEADER
    verdicts: List[Dict[str, Any]] = []

    for req in requests:
        cid = req["case_id"]
        bundle = retriever.retrieve(req)
        row = preds.get(cid)
        if row is None:
            verdicts.append({
                "case_id": cid,
                "structural_pass": False,
                "strategic_pass": False,
                "verdict": "FAIL",
                "reason": "Missing row in output CSV",
                "ref_alloc_match": False,
            })
            continue

        malformed: List[str] = []
        parsed_cells: Dict[str, Any] = {}
        for col in ["allocations_json", "decision_metrics_json", "creative_recommendations_json", "comparisons_json", "evidence_refs_json"]:
            try:
                parsed = json.loads(row.get(col, ""))
                if not isinstance(parsed, list) or any(not isinstance(item, dict) for item in parsed):
                    raise ValueError("must be a JSON array of objects")
                parsed_cells[col] = parsed
            except (TypeError, json.JSONDecodeError, ValueError) as exc:
                malformed.append(f"{col}: {exc}")
        allocation_errors: List[str] = []
        for i, alloc in enumerate(parsed_cells.get("allocations_json", [])):
            if not isinstance(alloc.get("ad_variant_id"), str) or not isinstance(alloc.get("scope"), dict):
                allocation_errors.append(f"allocation[{i}] missing ad_variant_id/scope object")
            elif not isinstance(alloc["scope"].get("scope_id"), str):
                allocation_errors.append(f"allocation[{i}] missing scope.scope_id")
            amount = alloc.get("allocation_usd")
            if not isinstance(amount, (int, float)) or isinstance(amount, bool):
                allocation_errors.append(f"allocation[{i}] has invalid allocation_usd")
        if malformed or allocation_errors:
            val = None
            structural_pass = False
        else:
            try:
                val = validator.validate(bundle, row)
                structural_pass = val.valid
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                val = None
                structural_pass = False
                malformed.append(f"validator error: {type(exc).__name__}: {exc}")
        # A global contract violation (duplicate/missing/extra IDs, bad header, or row count)
        # invalidates the submitted CSV even if an individual row is otherwise valid.
        if contract_issues:
            structural_pass = False

        # Strategic & coverage checks
        strat_issues: List[str] = []
        if val is not None and val.warnings:
            strat_issues.extend(val.warnings)
        strat_issues.extend(malformed)
        strat_issues.extend(allocation_errors)

        comps = parsed_cells.get("comparisons_json", [])
        creatives = parsed_cells.get("creative_recommendations_json", [])
        ev_refs = parsed_cells.get("evidence_refs_json", [])
        rationale = (row.get("rationale") or "").strip()

        if not ev_refs:
            strat_issues.append("Empty evidence_refs_json")
        if len(rationale) < 15:
            strat_issues.append("Rationale too short or empty")

        # Check analyzed A/B test coverage
        if bundle.ab_tests:
            cited_ab = {c.get("comparison_id") for c in comps if c.get("status") == "analyzed"}
            missing_ab = set(bundle.ab_tests.keys()) - cited_ab
            if missing_ab:
                strat_issues.append(f"Missing analyzed A/B test(s): {sorted(missing_ab)}")

        # Check proposed test when question explicitly asks to propose/test next
        asks_test = _asks_for_test_proposal(req["question"])
        if asks_test and not any(c.get("status") == "proposed" for c in comps):
            strat_issues.append("Question asks for a test proposal but no status='proposed' comparison found")

        ref_alloc_match = False
        ref_unalloc_match = False
        if cid in refs:
            ref_alloc_match = _norm_alloc(row["allocations_json"]) == _norm_alloc(refs[cid]["allocations_json"])
            ref_unalloc_match = abs(float(row["unallocated_budget_usd"]) - float(refs[cid]["unallocated_budget_usd"])) < 0.01

        strategic_pass = len(strat_issues) == 0
        verdict = "PASS" if (structural_pass and strategic_pass) else ("WARN" if structural_pass else "FAIL")
        tr = traces.get(cid, {})

        reason_parts = []
        if val is not None and val.errors:
            reason_parts.append("Errors: " + "; ".join(val.errors))
        if strat_issues:
            reason_parts.append("Issues: " + "; ".join(strat_issues))
        if not reason_parts:
            reason_parts.append("All structural, metric, citation, and coverage checks passed.")

        verdicts.append({
            "case_id": cid,
            "structural_pass": structural_pass,
            "strategic_pass": strategic_pass,
            "verdict": verdict,
            "reason": " | ".join(reason_parts),
            "ref_alloc_match": ref_alloc_match,
            "ref_unalloc_match": ref_unalloc_match,
            "retries": tr.get("retries", 0),
            "used_fallback": tr.get("used_fallback", False),
        })

    # Summary stats
    n = len(verdicts)
    struct_ok = sum(1 for v in verdicts if v["structural_pass"])
    strat_ok = sum(1 for v in verdicts if v["strategic_pass"])
    full_pass = sum(1 for v in verdicts if v["verdict"] == "PASS")
    fallbacks = sum(1 for v in verdicts if v.get("used_fallback"))
    retries = sum(int(v.get("retries", 0)) for v in verdicts)

    lines = [
        "# Evaluation Report",
        "",
        f"- **Input:** `{requests_filename}` ({len(requests)} requests)",
        f"- **Output:** `{output_csv.name}` (Header valid: `{header_ok}`, Rows: `{len(raw_rows)}`)",
        f"- **Structural & Constraint Pass:** `{struct_ok}/{n}`",
        f"- **Strategic & Coverage Pass:** `{strat_ok}/{n}`",
        f"- **Overall PASS (no errors or warnings):** `{full_pass}/{n}`",
        f"- **Retries:** `{retries}` | **Fallbacks:** `{fallbacks}`",
    ]
    if contract_issues:
        lines.extend(["", "## Output Contract Issues", ""] + [f"- {issue}" for issue in contract_issues])
    if refs:
        exact_a = sum(1 for v in verdicts if v["ref_alloc_match"])
        exact_u = sum(1 for v in verdicts if v["ref_unalloc_match"])
        lines.append(f"- **Reference Exact Allocation Match:** `{exact_a}/{n}` | **Unallocated Match:** `{exact_u}/{n}`")

    lines.extend(["", "## Per-Case Verdicts", "", "| case_id | verdict | structural | strategic | fallback | retries | notes |", "| --- | --- | --- | --- | --- | ---: | --- |"])
    for v in verdicts:
        notes = v["reason"].replace("|", "/").replace("\n", " ")
        lines.append(
            f"| {v['case_id']} | {v['verdict']} | {v['structural_pass']} | {v['strategic_pass']} | "
            f"{v.get('used_fallback', False)} | {v.get('retries', 0)} | {notes} |"
        )

    eval_md_out.parent.mkdir(parents=True, exist_ok=True)
    eval_md_out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Usage report
    if usage_json and usage_json.exists():
        u = json.loads(usage_json.read_text(encoding="utf-8"))
        cases_n = max(1, int(u.get("cases_processed", n)))
        by_model: Dict[str, Dict[str, Any]] = {}
        for rec in u.get("records", []):
            m = rec.get("model", "unknown")
            prov = rec.get("provider", "unknown")
            key = f"{prov} / {m}"
            if key not in by_model:
                by_model[key] = {"calls": 0, "in": 0, "out": 0, "cost": 0.0}
            by_model[key]["calls"] += 1
            by_model[key]["in"] += int(rec.get("input_tokens", 0))
            by_model[key]["out"] += int(rec.get("output_tokens", 0))
            by_model[key]["cost"] += float(rec.get("estimated_cost_usd", 0.0))

        tot_in = int(u.get("total_input_tokens", 0))
        tot_out = int(u.get("total_output_tokens", 0))
        tot_tok = tot_in + tot_out
        tot_cost = float(u.get("total_cost_usd", 0.0))

        ulines = [
            "# Token Usage and Cost Report",
            "",
            f"- **Input Dataset:** `{u.get('input_file', requests_filename)}` ({cases_n} requests)",
            f"- **Total Model Calls:** `{u.get('total_calls', 0)}`",
            f"- **Total Input Tokens:** `{tot_in:,}`",
            f"- **Total Output Tokens:** `{tot_out:,}`",
            f"- **Total Tokens:** `{tot_tok:,}` (Avg `{tot_tok / cases_n:,.1f}` tokens/request)",
            f"- **Estimated Total Cost:** `${tot_cost:.6f}` (Avg `${tot_cost / cases_n:.6f}`/request)",
            f"- **Retries:** `{u.get('retries', retries)}` | **Fallbacks:** `{u.get('fallbacks', fallbacks)}`",
            "",
            "## Per-Model Breakdown",
            "",
            "| Provider / Model | Calls | Input Tokens | Output Tokens | Total Tokens | Est. Cost (USD) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for key, stats in sorted(by_model.items()):
            t = stats["in"] + stats["out"]
            ulines.append(
                f"| {key} | {stats['calls']} | {stats['in']:,} | {stats['out']:,} | {t:,} | ${stats['cost']:.6f} |"
            )
        usage_md_out.parent.mkdir(parents=True, exist_ok=True)
        usage_md_out.write_text("\n".join(ulines) + "\n", encoding="utf-8")

    return {
        "total": n,
        "structural_pass": struct_ok,
        "strategic_pass": strat_ok,
        "full_pass": full_pass,
        "fallbacks": fallbacks,
        "retries": retries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate agent output.csv and traces.")
    parser.add_argument("--requests", default="marketing_requests.csv")
    parser.add_argument("--output", default=str(REPO_ROOT / "output.csv"))
    parser.add_argument("--traces", default=str(CODE_DIR / "evaluation" / "traces.jsonl"))
    parser.add_argument("--usage", default=str(CODE_DIR / "evaluation" / "usage_summary.json"))
    parser.add_argument("--reference", default="")
    parser.add_argument("--eval-md", default=str(CODE_DIR / "evaluation" / "evaluation.md"))
    parser.add_argument("--usage-md", default=str(CODE_DIR / "evaluation" / "usage_report.md"))
    args = parser.parse_args()

    summary = evaluate_run(
        requests_filename=args.requests,
        output_csv=Path(args.output),
        traces_jsonl=Path(args.traces) if args.traces else None,
        usage_json=Path(args.usage) if args.usage else None,
        reference_filename=args.reference or None,
        eval_md_out=Path(args.eval_md),
        usage_md_out=Path(args.usage_md),
    )
    print("Evaluation complete:", summary)


if __name__ == "__main__":
    main()
