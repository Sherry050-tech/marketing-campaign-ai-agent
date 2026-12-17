"""Main CLI entry point for generating output.csv and recording traces/usage."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tempfile
import re
from dataclasses import asdict
from pathlib import Path
from typing import List

from agent import AgentTrace, CampaignAgent
from creative_inspector import CreativeInspector
from data_loader import DatasetLoader
from evidence import EvidenceRetriever
from llm_client import GeminiClient, UsageRecord, UsageTracker
from validator import PlanValidator


REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def strategic_priority_score(request: dict, bundle: object) -> int:
    q = request["question"].lower()
    score = 0
    if any(k in q for k in ("creative", "copy", "image", "video", "visual", "hook", "headline", "cta", "edit", "variation", "asset")):
        score += 3
    if any(k in q for k in ("a/b", "experiment", "compare", "comparison", "test next", "follow-up test", "what to test", "single test")):
        score += 3
    if getattr(bundle, "ab_tests", {}):
        score += 2
    if any(k in q for k in ("why", "recommend", "strategy", "strategic", "what would change", "additional evidence")):
        score += 1
    return score


def write_output_csv(rows: list[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HackerRank Orchestrate Dec 2026 campaign agent.")
    parser.add_argument("--input", default="marketing_requests.csv", help="Input CSV filename under dataset/")
    parser.add_argument("--output", default=str(REPO_ROOT / "output.csv"), help="Output CSV path")
    parser.add_argument("--model", default="gemini-3.5-flash-lite", help="Gemini model ID")
    parser.add_argument("--limit", type=int, default=0, help="Optional max requests to process (0 = all)")
    parser.add_argument("--case-ids", default="", help="Optional comma-separated case_ids to run")
    parser.add_argument("--max-calls", type=int, default=1200, help="Hard API call cap")
    parser.add_argument("--max-cost-usd", type=float, default=5.0, help="Hard estimated cost cap in USD")
    parser.add_argument("--rpm", type=float, default=14.0, help="Max requests per minute pacing (0 to disable)")
    parser.add_argument("--trace-out", default=str(REPO_ROOT / "code" / "evaluation" / "traces.jsonl"), help="Trace JSONL path")
    parser.add_argument("--usage-out", default=str(REPO_ROOT / "code" / "evaluation" / "usage_summary.json"), help="Usage summary JSON path")
    parser.add_argument("--checkpoint", default=str(REPO_ROOT / "runtime" / "checkpoint.json"), help="Ignored runtime checkpoint path")
    parser.add_argument("--free-tier", action="store_true", help="Use a 450-attempt, single-attempt, cache-only execution mode")
    args = parser.parse_args()

    loader = DatasetLoader()
    retriever = EvidenceRetriever(loader)
    if args.free_tier:
        args.max_calls = 450
        args.max_cost_usd = float("inf")
    tracker = UsageTracker(max_calls=args.max_calls, max_cost_usd=args.max_cost_usd)
    min_interval = (60.0 / args.rpm) if args.rpm > 0 else 0.0
    llm_client = GeminiClient(
        model=args.model,
        tracker=tracker,
        min_interval_sec=min_interval,
        max_retries=0 if args.free_tier else 4,
    )
    inspector = CreativeInspector(llm_client=llm_client, cache_only=args.free_tier)
    validator = PlanValidator()
    agent = CampaignAgent(
        llm_client=llm_client,
        creative_inspector=inspector,
        validator=validator,
        allow_repair=not args.free_tier,
    )

    requests = loader.load_requests(args.input)
    if args.case_ids:
        wanted = {c.strip() for c in args.case_ids.split(",") if c.strip()}
        requests = [r for r in requests if r["case_id"] in wanted]
    if args.limit > 0:
        requests = requests[: args.limit]

    input_path = (loader.dataset_dir / args.input).resolve()
    input_hash = hashlib.sha256(input_path.read_bytes()).hexdigest()
    checkpoint_path = Path(args.checkpoint)
    checkpoint_meta = {
        "version": 2,
        "input": str(input_path),
        "input_sha256": input_hash,
        "model": args.model,
        "free_tier": args.free_tier,
        "max_retries": 0 if args.free_tier else 4,
        "cache_only_creatives": args.free_tier,
        "priority_strategy": "strategic-v2-score0-fallback" if args.free_tier else "input-order",
    }
    rows_by_case: dict[str, dict] = {}
    traces_by_case: dict[str, dict] = {}
    usage_records: list[dict] = []
    if checkpoint_path.exists():
        try:
            saved = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            if saved.get("metadata") == checkpoint_meta:
                rows_by_case = saved.get("rows", {})
                traces_by_case = saved.get("traces", {})
                usage_records = saved.get("usage_records", [])
                print(f"Resuming checkpoint: {len(rows_by_case)}/{len(requests)} completed")
            else:
                print("Ignoring incompatible checkpoint (input or model differs).")
        except (OSError, json.JSONDecodeError, TypeError):
            print("Ignoring unreadable checkpoint; no completed cases loaded.")

    for record in usage_records:
        try:
            tracker.record(UsageRecord(**record))
        except (TypeError, ValueError):
            usage_records = []
            tracker.records.clear()
            break

    def save_checkpoint() -> None:
        payload = {"metadata": checkpoint_meta, "rows": rows_by_case, "traces": traces_by_case, "usage_records": usage_records}
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(prefix=checkpoint_path.name + ".", suffix=".tmp", dir=checkpoint_path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
                json.dump(payload, f, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp_name, checkpoint_path)
        finally:
            if os.path.exists(temp_name):
                os.unlink(temp_name)

    request_bundles = [(req, retriever.retrieve(req)) for req in requests]
    if args.free_tier:
        def priority(item: tuple[dict, object]) -> tuple[int, str]:
            req, bundle = item
            return (-strategic_priority_score(req, bundle), req["case_id"])
        request_bundles.sort(key=priority)

    for idx, (req, bundle) in enumerate(request_bundles, 1):
        cid = req["case_id"]
        if cid in rows_by_case and cid in traces_by_case:
            print(f"Completed {len(rows_by_case)}/{len(requests)} | {cid} (skipped)")
            continue
        if args.free_tier and strategic_priority_score(req, bundle) == 0:
            packet = agent._build_evidence_packet(req, bundle)
            metrics = agent._deterministic_decision_metrics(bundle)
            row = agent._deterministic_fallback(bundle, packet, metrics, "score-0 allocation-focused case")
            validation = validator.validate(bundle, row)
            trace = AgentTrace(
                case_id=cid,
                used_fallback=True,
                retries=0,
                validation_valid=validation.valid,
                validation_errors=validation.errors,
                validation_warnings=validation.warnings,
                latency_ms=0.0,
                error=None,
            )
        else:
            row, trace = agent.run_case(req, bundle)
        if not trace.validation_valid:
            raise RuntimeError(f"Case {cid} did not produce a valid completed result: {trace.validation_errors}")
        rows_by_case[cid] = row
        traces_by_case[cid] = asdict(trace)
        usage_records = [asdict(r) for r in tracker.records]
        save_checkpoint()
        print(
            f"Completed {len(rows_by_case)}/{len(requests)} | {req['case_id']} | valid={trace.validation_valid} "
            f"| fallback={trace.used_fallback} | retries={trace.retries} | {trace.latency_ms}ms"
        )

    missing = [r["case_id"] for r in requests if r["case_id"] not in rows_by_case]
    if missing:
        raise RuntimeError(f"Run incomplete; missing cases: {missing[:10]}")
    rows = [rows_by_case[r["case_id"]] for r in requests]
    traces = [AgentTrace(**traces_by_case[r["case_id"]]) for r in requests]
    out_path = Path(args.output)
    write_output_csv(rows, out_path)

    trace_path = Path(args.trace_out)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with trace_path.open("w", encoding="utf-8", newline="\n") as f:
        for tr in traces:
            f.write(json.dumps(asdict(tr), ensure_ascii=False) + "\n")

    usage_summary = {
        "input_file": args.input,
        "cases_processed": len(requests),
        "total_calls": tracker.total_calls,
        "total_input_tokens": tracker.total_input_tokens,
        "total_output_tokens": tracker.total_output_tokens,
        "total_cost_usd": tracker.total_cost_usd,
        "fallbacks": sum(1 for t in traces if t.used_fallback),
        "retries": sum(t.retries for t in traces),
        "records": usage_records,
    }
    usage_path = Path(args.usage_out)
    usage_path.parent.mkdir(parents=True, exist_ok=True)
    usage_path.write_text(json.dumps(usage_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"\nDone: {len(rows)} rows -> {out_path} | calls={tracker.total_calls} "
        f"| tokens=({tracker.total_input_tokens},{tracker.total_output_tokens}) "
        f"| est_cost=${tracker.total_cost_usd:.6f}"
    )


if __name__ == "__main__":
    main()
