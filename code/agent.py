"""Single-agent reasoning pipeline with deterministic metrics, validation, 1-retry repair, and safe fallback."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from pydantic import BaseModel

from creative_inspector import CreativeInspector
from evidence import EvidenceBundle, compute_reservation_projection
from llm_client import BaseLLMClient
from validator import PlanValidator, ValidationResult


class AllocationItem(BaseModel):
    ad_variant_id: str
    scope_id: str
    allocation_usd: float


class CreativeRecItem(BaseModel):
    ad_variant_id: Optional[str] = None
    element: str
    proposed_change: str
    reference: Optional[str] = None
    reason: Optional[str] = None
    source_id: Optional[str] = None


class ComparisonItem(BaseModel):
    status: str  # "analyzed" or "proposed"
    comparison_id: Optional[str] = None
    arms: List[str]
    varied: List[str]
    held_fixed: List[str]
    finding: Optional[str] = None
    decision_rule: Optional[str] = None
    estimated_cost_usd: Optional[float] = None
    available_for_test_usd: Optional[float] = None
    fits_budget: Optional[bool] = None
    fits_deadline: Optional[bool] = None


class EvidenceRefItem(BaseModel):
    source_id: str
    detail: str


class AgentPlanSchema(BaseModel):
    allocations: List[AllocationItem]
    unallocated_budget_usd: float
    creative_recommendations: List[CreativeRecItem]
    comparisons: List[ComparisonItem]
    evidence_refs: List[EvidenceRefItem]
    rationale: str


SYSTEM_INSTRUCTION = """You are a senior marketing analytics agent. Produce a JSON campaign budget allocation plan strictly grounded in the provided Evidence Packet.

Rules:
1. NEVER use evidence after `as_of`. Only cite `source_id` values listed in `valid_source_ids`.
2. Allocate ONLY to variants in `allocatable_candidates` (which are already verified eligible, confirmed-secondary-passing, and within `as_of` caps). Never invent eligibility or allocate to excluded/pending variants.
3. Use `deterministic_baseline_allocation` as your allocation plan unless the question or creative/copy evidence explicitly disqualifies a candidate (e.g., wrong language/market in ad copy or creative). Never confuse historical spend with future caps, never subtract historical spend from `budget_usd`, and never split a scope onto a worse ad when the best ad can take the full cap.
4. `unallocated_budget_usd` MUST equal `budget_usd - sum(allocations)` (do NOT subtract proposed test costs from rollout budget). If `allocatable_candidates` is empty, return `allocations: []` and `unallocated_budget_usd: budget_usd`.
5. Never treat `pending`, `partial_window`, or `unavailable` metrics as `confirmed`. Distinguish `as_of` from `decision_deadline`.
6. When `ab_tests` exist, include `status: "analyzed"` entries in `comparisons` using the exact `comparison_id` and `arm_id`s, reporting pooled spend, outcomes, and secondary limit results.
7. Whenever `request.question` asks what to test, compare, or run next (or asks for a follow-up experiment), you MUST include a `status: "proposed"` entry in `comparisons` (with `comparison_id: null`, `arms`, `varied`, `held_fixed`, `decision_rule`, plus `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline` if test prices/deadlines are mentioned).
8. When the question asks for a creative edit, new creative, or inspecting copy/image/video, include grounded `creative_recommendations` citing exact timestamps, copy, or visual details from `ads`/`creative_inspections`/`video_segments`.
9. Keep `rationale` concise (2-4 sentences) and factual."""


@dataclass
class AgentTrace:
    case_id: str
    used_fallback: bool
    retries: int
    validation_valid: bool
    validation_errors: List[str] = field(default_factory=list)
    validation_warnings: List[str] = field(default_factory=list)
    latency_ms: float = 0.0
    error: Optional[str] = None


class CampaignAgent:
    """Orchestrates evidence formatting, creative inspection, LLM reasoning, validation, and fallback."""

    def __init__(
        self,
        llm_client: BaseLLMClient,
        creative_inspector: CreativeInspector,
        validator: Optional[PlanValidator] = None,
        inspect_creatives: bool = True,
        allow_repair: bool = True,
    ) -> None:
        self.llm_client = llm_client
        self.creative_inspector = creative_inspector
        self.validator = validator or PlanValidator()
        self.inspect_creatives = inspect_creatives
        self.allow_repair = allow_repair

    def run_case(
        self,
        request: Dict[str, str],
        bundle: EvidenceBundle,
    ) -> tuple[Dict[str, Any], AgentTrace]:
        t0 = time.perf_counter()
        packet = self._build_evidence_packet(request, bundle)
        det_metrics = self._deterministic_decision_metrics(bundle)

        prompt = (
            "Analyze the following Evidence Packet and return the campaign plan JSON matching the schema.\n\n"
            + json.dumps(packet, ensure_ascii=False, indent=2)
        )

        retries = 0
        last_val = ValidationResult(valid=False, errors=["Not executed"])
        row: Optional[Dict[str, Any]] = None
        err_msg: Optional[str] = None

        try:
            resp = self.llm_client.generate_json(
                prompt=prompt,
                system_instruction=SYSTEM_INSTRUCTION,
                response_schema=AgentPlanSchema,
                case_id=bundle.case_id,
                purpose="plan_generation",
            )
            row = self._to_output_row(bundle.case_id, resp.parsed_json, det_metrics)
            last_val = self.validator.validate(bundle, row)

            # Bounded 1-retry repair if validation fails or has citation warnings
            if self.allow_repair and (not last_val.valid or last_val.warnings):
                retries = 1
                repair_prompt = (
                    f"{prompt}\n\n"
                    f"Your previous JSON failed deterministic validation:\n"
                    f"Errors: {last_val.errors}\n"
                    f"Warnings: {last_val.warnings}\n"
                    f"Previous output: {json.dumps(resp.parsed_json, ensure_ascii=False)}\n"
                    f"Fix all errors and warnings strictly using the Evidence Packet."
                )
                resp2 = self.llm_client.generate_json(
                    prompt=repair_prompt,
                    system_instruction=SYSTEM_INSTRUCTION,
                    response_schema=AgentPlanSchema,
                    case_id=bundle.case_id,
                    purpose="plan_repair",
                )
                row = self._to_output_row(bundle.case_id, resp2.parsed_json, det_metrics)
                last_val = self.validator.validate(bundle, row)
        except Exception as e:
            err_msg = f"{type(e).__name__}: {e}"

        used_fallback = False
        if row is None or not last_val.valid:
            used_fallback = True
            row = self._deterministic_fallback(bundle, packet, det_metrics, err_msg or "; ".join(last_val.errors))
            last_val = self.validator.validate(bundle, row)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        trace = AgentTrace(
            case_id=bundle.case_id,
            used_fallback=used_fallback,
            retries=retries,
            validation_valid=last_val.valid,
            validation_errors=last_val.errors,
            validation_warnings=last_val.warnings,
            latency_ms=latency_ms,
            error=err_msg,
        )
        return row, trace

    def _build_evidence_packet(
        self,
        request: Dict[str, str],
        bundle: EvidenceBundle,
    ) -> Dict[str, Any]:
        # Inspect creatives once (cached by media_path)
        creative_inspections: Dict[str, Any] = {}
        if self.inspect_creatives:
            for ad in list(bundle.ads.values()) + list(bundle.peer_ads.values()):
                mp = ad.get("media_path")
                if mp and mp not in creative_inspections:
                    try:
                        creative_inspections[mp] = self.creative_inspector.inspect(mp, case_id=bundle.case_id)
                    except Exception as e:
                        creative_inspections[mp] = {
                            "status": "inspection_error",
                            "media_path": mp,
                            "error": f"{type(e).__name__}: {e}",
                        }

        # Compute deterministic reservation projections when applicable
        reservation_projections: List[Dict[str, Any]] = []
        if bundle.objective == "net_value" and bundle.outcome_value_usd is None and bundle.incentive_cost_usd is not None:
            for m in bundle.ad_scope_metrics:
                if m.get("eligible") != 1:
                    continue
                sid = m["scope"]["scope_id"]
                aid = m["ad_variant_id"]
                lim = bundle.active_ad_limits.get((sid, aid))
                if not lim:
                    continue
                match = re.search(r"Contribution is \$([0-9]+(?:\.[0-9]+)?)", lim.get("reason") or "")
                contrib = float(match.group(1)) if match else None
                res_price = lim.get("max_spend_usd")
                proj = compute_reservation_projection(
                    reservation_price_usd=res_price,
                    historical_spend_usd=m["spend_usd"],
                    historical_qualifying_outcomes=m["qualifying_outcomes"],
                    signed_contribution_usd=contrib,
                    incentive_cost_usd=bundle.incentive_cost_usd,
                )
                reservation_projections.append({
                    "ad_variant_id": aid,
                    "scope_id": sid,
                    "limit_id": lim["limit_id"],
                    "reservation_price_usd": res_price,
                    "signed_contribution_usd": contrib,
                    "incentive_cost_usd": bundle.incentive_cost_usd,
                    **proj,
                })

        # Build deterministic allocatable_candidates and baseline allocation
        allocatable_candidates = self._build_allocatable_candidates(
            bundle, reservation_projections, request.get("question", "")
        )
        baseline_alloc, baseline_unalloc = self._compute_baseline_allocation(
            bundle, allocatable_candidates, reservation_projections
        )

        return {
            "request": {
                "case_id": bundle.case_id,
                "campaign_id": bundle.campaign_id,
                "question": request["question"],
                "as_of": bundle.as_of,
                "decision_deadline": bundle.decision_deadline,
                "budget_usd": bundle.budget_usd,
                "objective": bundle.objective,
                "success_event": bundle.success_event,
                "outcome_value_usd": bundle.outcome_value_usd,
                "incentive_cost_usd": bundle.incentive_cost_usd,
                "secondary_metric": bundle.secondary_metric,
                "secondary_operator": bundle.secondary_operator,
                "secondary_limit_pct": bundle.secondary_limit_pct,
            },
            "campaign_brief": bundle.brief["content"] if bundle.brief else None,
            "scopes": list(bundle.scopes.values()),
            "allocatable_candidates": allocatable_candidates,
            "deterministic_baseline_allocation": {
                "allocations": baseline_alloc,
                "unallocated_budget_usd": baseline_unalloc,
            },
            "all_ad_scope_metrics": bundle.ad_scope_metrics,
            "active_ad_limits": list(bundle.active_ad_limits.values()),
            "reservation_projections": reservation_projections,
            "ab_tests": list(bundle.ab_tests.values()),
            "video_segments": bundle.video_segments,
            "ads": list(bundle.ads.values()),
            "peer_ads": list(bundle.peer_ads.values()),
            "peer_deliveries": bundle.peer_deliveries,
            "peer_outcome_reports": bundle.peer_outcome_reports,
            "peer_secondary_reports": bundle.peer_secondary_reports,
            "creative_inspections": creative_inspections,
            "valid_source_ids": sorted(bundle.valid_source_ids),
        }

    @staticmethod
    def _build_allocatable_candidates(
        bundle: EvidenceBundle,
        reservation_projections: List[Dict[str, Any]],
        question: str = "",
    ) -> List[Dict[str, Any]]:
        """Build ranked list of strictly eligible, constraint-passing candidates."""
        proj_map = {
            (p["ad_variant_id"], p["scope_id"]): p
            for p in reservation_projections
        }
        required_terms = CampaignAgent._required_creative_terms(question)
        candidates: List[Dict[str, Any]] = []
        for m in bundle.ad_scope_metrics:
            if m.get("eligible") != 1 or m.get("ad_source") != "campaign":
                continue
            if m["secondary"]["status"] != "confirmed" or m["secondary"]["meets_limit"] is not True:
                continue

            aid = m["ad_variant_id"]
            sid = m["scope"]["scope_id"]
            if required_terms:
                ad = bundle.ads.get(aid) or {}
                searchable = " ".join(
                    str(ad.get(field) or "")
                    for field in ("ad_copy", "media_path", "cta")
                ).lower()
                if not all(term in searchable for term in required_terms):
                    continue
            scope_cap = bundle.scopes[sid].get("max_spend_usd")
            lim = bundle.active_ad_limits.get((sid, aid))
            ad_cap = lim.get("max_spend_usd") if lim else None

            caps = [bundle.budget_usd]
            if scope_cap is not None:
                caps.append(float(scope_cap))
            if ad_cap is not None:
                caps.append(float(ad_cap))
            max_alloc = round(min(caps), 2)
            if max_alloc <= 0:
                continue

            rp = proj_map.get((aid, sid))
            if rp is not None:
                pval = rp.get("projected_net_value_usd")
                if pval is None or pval <= 0:
                    continue
                rank_score = float(pval)
                nv_per_dollar = None
            else:
                if m["primary"]["status"] != "confirmed" or m["primary"]["value"] is None:
                    continue
                pval = float(m["primary"]["value"])
                if bundle.objective == "cost_per_outcome":
                    rank_score = -pval
                    nv_per_dollar = None
                elif bundle.objective == "max_confirmed_outcomes":
                    rank_score = pval
                    nv_per_dollar = None
                elif bundle.objective == "net_value":
                    if pval <= 0:
                        continue
                    spend = float(m["spend_usd"] or 0.0)
                    nv_per_dollar = round(pval / spend, 4) if spend > 0 else pval
                    rank_score = nv_per_dollar
                else:
                    rank_score = 0.0
                    nv_per_dollar = None

            candidates.append({
                "ad_variant_id": aid,
                "scope_id": sid,
                "max_allocatable_usd": max_alloc,
                "scope_max_spend_usd": scope_cap,
                "ad_limit_max_spend_usd": ad_cap,
                "primary_metric": m["primary"],
                "secondary_metric": m["secondary"],
                "historical_outcomes": m["qualifying_outcomes"],
                "net_value_per_dollar": nv_per_dollar,
                "reservation_projection": rp,
                "rank_score": rank_score,
                "evidence_ids": m["delivery_ids"],
            })

        candidates.sort(key=lambda c: c["rank_score"], reverse=True)
        for idx, c in enumerate(candidates, 1):
            c["rank"] = idx
            c.pop("rank_score", None)
        return candidates

    @staticmethod
    def _required_creative_terms(question: str) -> List[str]:
        """Extract explicit product/creative requirements without hardcoding brands."""
        q = question.lower()
        matches = re.findall(r"\buse\s+(?:the\s+)?(.+?)\s+creative\b", q)
        generic = {
            "approved", "current", "existing", "shipped", "rollout", "the",
            "this", "that", "new", "same", "required",
        }
        for phrase in matches:
            tokens = [
                token for token in re.findall(r"[a-z0-9]+", phrase)
                if token not in generic
            ]
            if tokens:
                return tokens
        return []

    @staticmethod
    def _compute_baseline_allocation(
        bundle: EvidenceBundle,
        allocatable_candidates: List[Dict[str, Any]],
        reservation_projections: List[Dict[str, Any]],
    ) -> tuple[List[Dict[str, Any]], float]:
        """Greedy deterministic baseline allocation over ranked allocatable_candidates."""
        remaining_budget = bundle.budget_usd
        allocations: List[Dict[str, Any]] = []
        scope_used: Dict[str, float] = {}

        if reservation_projections:
            # At most one full-budget reservation
            for c in allocatable_candidates:
                rp = c.get("reservation_projection")
                if not rp:
                    continue
                price = round(float(rp["reservation_price_usd"] or 0.0), 2)
                if 0 < price <= remaining_budget + 1e-6:
                    allocations.append({
                        "ad_variant_id": c["ad_variant_id"],
                        "scope_id": c["scope_id"],
                        "allocation_usd": price,
                    })
                    remaining_budget = round(remaining_budget - price, 2)
                    break
        else:
            for c in allocatable_candidates:
                if remaining_budget <= 1e-6:
                    break
                sid = c["scope_id"]
                scope_cap = c["scope_max_spend_usd"]
                scope_rem = (float(scope_cap) - scope_used.get(sid, 0.0)) if scope_cap is not None else remaining_budget
                ad_cap = float(c["ad_limit_max_spend_usd"]) if c["ad_limit_max_spend_usd"] is not None else remaining_budget
                amt = round(max(0.0, min(remaining_budget, scope_rem, ad_cap)), 2)
                if amt > 0:
                    allocations.append({
                        "ad_variant_id": c["ad_variant_id"],
                        "scope_id": sid,
                        "allocation_usd": amt,
                    })
                    remaining_budget = round(remaining_budget - amt, 2)
                    scope_used[sid] = scope_used.get(sid, 0.0) + amt

        unallocated = round(max(0.0, remaining_budget), 2)
        return allocations, (int(unallocated) if unallocated.is_integer() else unallocated)

    @staticmethod
    def _deterministic_decision_metrics(bundle: EvidenceBundle) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for m in bundle.ad_scope_metrics:
            entry: Dict[str, Any] = {
                "ad_variant_id": m["ad_variant_id"],
                "scope": m["scope"],
                "primary": m["primary"],
                "secondary": m["secondary"],
            }
            if m["spend_usd"] is not None:
                entry["spend_usd"] = m["spend_usd"]
            if m["qualifying_outcomes"] is not None:
                entry["qualifying_outcomes"] = m["qualifying_outcomes"]
            out.append(entry)
        return out

    @staticmethod
    def _to_output_row(
        case_id: str,
        parsed: Optional[Dict[str, Any]],
        det_metrics: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        if not isinstance(parsed, dict):
            raise ValueError("LLM did not return a JSON object")

        allocations = [
            {
                "ad_variant_id": a["ad_variant_id"],
                "scope": {"scope_id": a["scope_id"]},
                "allocation_usd": round(float(a["allocation_usd"]), 2),
            }
            for a in (parsed.get("allocations") or [])
            if float(a.get("allocation_usd", 0)) > 0
        ]
        unallocated = round(float(parsed.get("unallocated_budget_usd", 0.0)), 2)

        creative_recs = [
            {k: v for k, v in rec.items() if v is not None or k == "ad_variant_id"}
            for rec in (parsed.get("creative_recommendations") or [])
        ]
        comparisons = [
            {k: v for k, v in comp.items() if v is not None or k == "comparison_id"}
            for comp in (parsed.get("comparisons") or [])
        ]
        evidence_refs = parsed.get("evidence_refs") or []
        rationale = str(parsed.get("rationale") or "").strip()

        return {
            "case_id": case_id,
            "allocations_json": json.dumps(allocations, separators=(",", ":"), ensure_ascii=False),
            "unallocated_budget_usd": int(unallocated) if unallocated.is_integer() else unallocated,
            "decision_metrics_json": json.dumps(det_metrics, separators=(",", ":"), ensure_ascii=False),
            "creative_recommendations_json": json.dumps(creative_recs, separators=(",", ":"), ensure_ascii=False),
            "comparisons_json": json.dumps(comparisons, separators=(",", ":"), ensure_ascii=False),
            "evidence_refs_json": json.dumps(evidence_refs, separators=(",", ":"), ensure_ascii=False),
            "rationale": rationale,
        }

    @staticmethod
    def _deterministic_fallback(
        bundle: EvidenceBundle,
        packet: Dict[str, Any],
        det_metrics: List[Dict[str, Any]],
        reason: str,
    ) -> Dict[str, Any]:
        """Safe deterministic allocation respecting all caps and secondary limits."""
        remaining_budget = bundle.budget_usd
        allocations: List[Dict[str, Any]] = []
        scope_used: Dict[str, float] = {}

        # Reservation mode
        res_projs = packet.get("reservation_projections") or []
        if res_projs:
            best = None
            for rp in res_projs:
                val = rp.get("projected_net_value_usd")
                if val is None or val <= 0:
                    continue
                # Check secondary limit
                m = next(
                    (x for x in bundle.ad_scope_metrics
                     if x["ad_variant_id"] == rp["ad_variant_id"] and x["scope"]["scope_id"] == rp["scope_id"]),
                    None,
                )
                if not m or m["secondary"]["status"] != "confirmed" or m["secondary"]["meets_limit"] is not True:
                    continue
                price = float(rp["reservation_price_usd"] or 0.0)
                if price <= remaining_budget + 1e-6:
                    if best is None or val > best[0]:
                        best = (val, rp)
            if best is not None:
                rp = best[1]
                price = round(float(rp["reservation_price_usd"]), 2)
                allocations.append({
                    "ad_variant_id": rp["ad_variant_id"],
                    "scope": {"scope_id": rp["scope_id"]},
                    "allocation_usd": price,
                })
                remaining_budget = round(remaining_budget - price, 2)
        else:
            # Standard greedy ranking over eligible confirmed-secondary campaign ads
            candidates = []
            required_terms = CampaignAgent._required_creative_terms(
                packet.get("request", {}).get("question", "")
            )
            for m in bundle.ad_scope_metrics:
                if m.get("eligible") != 1 or m.get("ad_source") != "campaign":
                    continue
                if m["secondary"]["status"] != "confirmed" or m["secondary"]["meets_limit"] is not True:
                    continue
                if m["primary"]["status"] != "confirmed" or m["primary"]["value"] is None:
                    continue
                if required_terms:
                    ad = bundle.ads.get(m["ad_variant_id"]) or {}
                    searchable = " ".join(
                        str(ad.get(field) or "")
                        for field in ("ad_copy", "media_path", "cta")
                    ).lower()
                    if not all(term in searchable for term in required_terms):
                        continue
                if bundle.objective == "cost_per_outcome":
                    score = -float(m["primary"]["value"])
                elif bundle.objective == "max_confirmed_outcomes":
                    score = float(m["primary"]["value"])
                elif bundle.objective == "net_value":
                    spend = float(m["spend_usd"] or 0.0)
                    score = float(m["primary"]["value"]) / spend if spend > 0 else float(m["primary"]["value"])
                    if float(m["primary"]["value"]) <= 0:
                        continue
                else:
                    score = 0.0
                candidates.append((score, m))

            candidates.sort(key=lambda x: x[0], reverse=True)
            for _, m in candidates:
                if remaining_budget <= 1e-6:
                    break
                aid = m["ad_variant_id"]
                sid = m["scope"]["scope_id"]
                scope_cap = bundle.scopes[sid].get("max_spend_usd")
                scope_rem = (float(scope_cap) - scope_used.get(sid, 0.0)) if scope_cap is not None else remaining_budget
                lim = bundle.active_ad_limits.get((sid, aid))
                ad_cap = float(lim["max_spend_usd"]) if (lim and lim.get("max_spend_usd") is not None) else remaining_budget
                amt = round(max(0.0, min(remaining_budget, scope_rem, ad_cap)), 2)
                if amt > 0:
                    allocations.append({
                        "ad_variant_id": aid,
                        "scope": {"scope_id": sid},
                        "allocation_usd": amt,
                    })
                    remaining_budget = round(remaining_budget - amt, 2)
                    scope_used[sid] = scope_used.get(sid, 0.0) + amt

        unallocated = round(max(0.0, remaining_budget), 2)
        creative_recs = CampaignAgent._deterministic_creative_recommendations(bundle, packet)
        comparisons = CampaignAgent._deterministic_comparisons(bundle)
        proposed = CampaignAgent._deterministic_proposed_test(bundle, packet)
        if proposed is not None:
            comparisons.append(proposed)
        refs = [{"source_id": bundle.case_id, "detail": f"Budget ${bundle.budget_usd} at cutoff {bundle.as_of}"}]
        for comp in comparisons:
            for arm in comp.get("arms", []):
                for delivery_id in next((a.get("delivery_ids", []) for a in bundle.ab_tests.get(comp.get("comparison_id"), {}).get("arms", {}).values() if a.get("arm_id") == arm), []):
                    if delivery_id in bundle.valid_source_ids:
                        refs.append({"source_id": delivery_id, "detail": f"Confirmed evidence for {comp['comparison_id']} {arm}."})
        return {
            "case_id": bundle.case_id,
            "allocations_json": json.dumps(allocations, separators=(",", ":"), ensure_ascii=False),
            "unallocated_budget_usd": int(unallocated) if unallocated.is_integer() else unallocated,
            "decision_metrics_json": json.dumps(det_metrics, separators=(",", ":"), ensure_ascii=False),
            "creative_recommendations_json": json.dumps(creative_recs, separators=(",", ":"), ensure_ascii=False),
            "comparisons_json": json.dumps(comparisons, separators=(",", ":"), ensure_ascii=False),
            "evidence_refs_json": json.dumps(refs, separators=(",", ":"), ensure_ascii=False),
            "rationale": f"Deterministic fallback applied ({reason}). Allocated only to eligible variants meeting secondary limits and caps.",
        }

    @staticmethod
    def _deterministic_comparisons(bundle: EvidenceBundle) -> List[Dict[str, Any]]:
        """Summarize only confirmed A/B evidence; never infer a winner from pending data."""
        out: List[Dict[str, Any]] = []
        for comparison_id, comp in bundle.ab_tests.items():
            arms = comp.get("arms", {})
            arm_ids = list(arms.keys())
            confirmed = [a for a in arms.values() if a.get("qualifying_outcomes") is not None and a.get("secondary", {}).get("status") == "confirmed"]
            item: Dict[str, Any] = {
                "status": "analyzed",
                "comparison_id": comparison_id,
                "arms": arm_ids,
                "varied": ["experiment_arm"],
                "held_fixed": [],
            }
            if len(confirmed) == len(arms) and len(confirmed) >= 2:
                ranked = sorted(arms.items(), key=lambda x: (float(x[1].get("qualifying_outcomes", 0)), -float(x[1].get("spend_usd", 0))), reverse=True)
                winner_id, winner = ranked[0]
                item["finding"] = f"{winner_id} produced the highest confirmed qualifying-outcome count ({winner['qualifying_outcomes']}) among the tested arms; all arms had confirmed secondary evidence."
                item["decision_rule"] = "Prefer the arm with the highest confirmed qualifying-outcome count while meeting the secondary limit."
            else:
                item["finding"] = "Comparison evidence is incomplete or pending; no arm is declared superior."
                item["decision_rule"] = "Do not select a comparison winner until all required outcome and secondary evidence is confirmed."
            out.append(item)
        return out

    @staticmethod
    def _asks_for_test_proposal(question: str) -> bool:
        q = question.lower()
        patterns = (
            r"\bpropose\s+(?:one\s+)?(?:a\s+)?(?:follow[- ]up\s+)?(?:a/?b\s+)?test\b",
            r"\bfollow[- ]up\s+test\b",
            r"\btest\s+next\b",
            r"\bwhat\s+to\s+test\b",
            r"\bsingle\s+test\b",
        )
        return any(re.search(pattern, q) for pattern in patterns)

    @staticmethod
    def _deterministic_proposed_test(bundle: EvidenceBundle, packet: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Create only a conceptual, evidence-grounded follow-up test when explicitly requested."""
        if not CampaignAgent._asks_for_test_proposal(packet.get("request", {}).get("question", "")):
            return None
        req = packet["request"]
        secondary = req.get("secondary_metric")
        operator = req.get("secondary_operator")
        limit = req.get("secondary_limit_pct")
        fixed = ["eligible audience", "placement", "offer", "destination", "CTA"]
        rule = "Switch to the rollout-ready presentation edit only if its confirmed primary cost per outcome is lower"
        if secondary and operator and limit not in (None, ""):
            rule += f" and {secondary} remains {operator} {limit}% after both arms settle"
        rule += "."
        return {
            "status": "proposed",
            "comparison_id": None,
            "arms": ["current approved cue", "rollout-ready presentation edit"],
            "varied": ["presentation cue in the rollout-ready creative"],
            "held_fixed": fixed,
            "decision_rule": rule,
        }

    @staticmethod
    def _deterministic_creative_recommendations(bundle: EvidenceBundle, packet: Dict[str, Any]) -> List[Dict[str, Any]]:
        q = (packet.get("request", {}).get("question") or "").lower()
        if not any(k in q for k in ("creative", "copy", "image", "video", "visual", "hook", "headline", "cta", "edit", "variation", "asset")):
            return []
        out: List[Dict[str, Any]] = []
        inspections = packet.get("creative_inspections", {})
        for ad in bundle.ads.values():
            media = ad.get("media_path")
            details = inspections.get(media, {}) if media else {}
            if details.get("status") != "inspected":
                continue
            body = details.get("details") or {}
            visible = body.get("visible_text") or []
            elements = body.get("key_elements") or []
            timestamps = body.get("timestamp_highlights") or []
            evidence = "; ".join(str(x) for x in (visible[:2] + elements[:2] + timestamps[:1]))
            if not evidence:
                continue
            out.append({
                "ad_variant_id": ad.get("ad_id"),
                "element": "creative execution",
                "proposed_change": f"Keep the observed message and visual treatment grounded in: {evidence}.",
                "reference": media,
                "reason": "Recommendation is limited to details present in the cached creative inspection.",
                "source_id": ad.get("ad_id"),
            })
            break
        return out
