"""Deterministic validator for campaign allocation plans and evidence citations."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List

from evidence import EvidenceBundle


@dataclass
class ValidationResult:
    valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


class PlanValidator:
    """Validates a candidate output row against deterministic constraints."""

    def validate(self, bundle: EvidenceBundle, plan: Dict[str, Any]) -> ValidationResult:
        errors: List[str] = []
        warnings: List[str] = []

        allocations = self._parse_json_list(plan.get("allocations_json"), "allocations_json", errors)
        decision_metrics = self._parse_json_list(plan.get("decision_metrics_json"), "decision_metrics_json", errors)
        evidence_refs = self._parse_json_list(plan.get("evidence_refs_json"), "evidence_refs_json", errors)
        comparisons = self._parse_json_list(plan.get("comparisons_json"), "comparisons_json", errors)

        try:
            unallocated = float(plan.get("unallocated_budget_usd"))
        except (TypeError, ValueError):
            errors.append(f"Invalid unallocated_budget_usd: {plan.get('unallocated_budget_usd')!r}")
            unallocated = 0.0

        if unallocated < -1e-6:
            errors.append(f"Negative unallocated_budget_usd: {unallocated}")

        # Index reconstructed ad-scope metrics
        metric_map = {
            (m["ad_variant_id"], m["scope"]["scope_id"]): m
            for m in bundle.ad_scope_metrics
        }

        total_allocated = 0.0
        scope_spend: Dict[str, float] = defaultdict(float)

        for alloc in allocations:
            ad_id = alloc.get("ad_variant_id")
            scope_obj = alloc.get("scope") or {}
            scope_id = scope_obj.get("scope_id")
            amt = alloc.get("allocation_usd")

            if not isinstance(amt, (int, float)) or amt < 0:
                errors.append(f"Invalid allocation_usd for ({ad_id}, {scope_id}): {amt!r}")
                continue
            total_allocated += float(amt)
            scope_spend[scope_id] += float(amt)

            # Scope eligibility
            scope = bundle.scopes.get(scope_id)
            if scope is None:
                errors.append(f"Unknown scope_id in allocation: {scope_id}")
                continue
            if scope.get("eligible") != 1:
                errors.append(f"Ineligible scope {scope_id} (eligible={scope.get('eligible')})")

            # Ad existence and source
            ad = bundle.ads.get(ad_id)
            if ad is None:
                errors.append(f"Unknown ad_variant_id in allocation: {ad_id}")
            elif ad.get("ad_source") != "campaign":
                errors.append(f"Non-campaign ad allocated: {ad_id} ({ad.get('ad_source')})")

            # Ad limit cap
            lim = bundle.active_ad_limits.get((scope_id, ad_id))
            if lim is not None and lim.get("max_spend_usd") is not None:
                if float(amt) > float(lim["max_spend_usd"]) + 1e-6:
                    errors.append(
                        f"Allocation {amt} exceeds ad_limit {lim['max_spend_usd']} for ({ad_id}, {scope_id})"
                    )

            # Secondary metric compliance
            m = metric_map.get((ad_id, scope_id))
            if m is not None:
                sec = m["secondary"]
                if sec["status"] != "confirmed" or sec["meets_limit"] is not True:
                    errors.append(
                        f"Allocated ({ad_id}, {scope_id}) fails/pending secondary limit: "
                        f"status={sec['status']}, meets_limit={sec['meets_limit']}"
                    )

        # Scope spend caps
        for scope_id, spend in scope_spend.items():
            scope = bundle.scopes.get(scope_id)
            if scope and scope.get("max_spend_usd") is not None:
                cap = float(scope["max_spend_usd"])
                if spend > cap + 1e-6:
                    errors.append(f"Scope {scope_id} total spend {spend} exceeds max_spend_usd {cap}")

        # Budget reconciliation
        if abs((total_allocated + unallocated) - bundle.budget_usd) > 1e-4:
            errors.append(
                f"Budget mismatch: allocated={total_allocated} + unallocated={unallocated} "
                f"!= budget_usd={bundle.budget_usd}"
            )

        # Evidence refs check
        for ref in evidence_refs:
            sid = ref.get("source_id")
            if sid and sid not in bundle.valid_source_ids:
                warnings.append(f"Citation source_id not in as_of-filtered evidence: {sid}")

        # Completed comparisons must be backed by the retrieved experiment and
        # must use its recorded arm identifiers. Ordinary ad comparisons are
        # not completed A/B experiments. Proposed tests may use conceptual
        # arm names, but must not invent statistical significance thresholds.
        for idx, comp in enumerate(comparisons):
            if not isinstance(comp, dict):
                errors.append(f"comparisons_json[{idx}] must be an object")
                continue
            status = comp.get("status")
            if status == "analyzed":
                comparison_id = comp.get("comparison_id")
                experiment = bundle.ab_tests.get(comparison_id)
                if not experiment:
                    errors.append(
                        f"Analyzed comparison {comparison_id!r} is not a retrieved completed experiment"
                    )
                    continue
                expected_arms = set((experiment.get("arms") or {}).keys())
                actual_arms = set(comp.get("arms") or [])
                if actual_arms != expected_arms:
                    errors.append(
                        f"Analyzed comparison {comparison_id!r} arms {sorted(actual_arms)!r} "
                        f"do not match recorded arms {sorted(expected_arms)!r}"
                    )
            elif status == "proposed":
                decision_rule = str(comp.get("decision_rule") or "").lower()
                if any(term in decision_rule for term in ("statistically significant", "statistical significance", "p-value", "confidence interval")):
                    errors.append(
                        "Proposed decision rule introduces an unsupported statistical threshold"
                    )

        # Check decision_metrics_json primary/secondary against reconstructed values
        for dm in decision_metrics:
            ad_id = dm.get("ad_variant_id")
            scope_id = (dm.get("scope") or {}).get("scope_id")
            rec = metric_map.get((ad_id, scope_id))
            if rec is None:
                warnings.append(f"decision_metrics entry ({ad_id}, {scope_id}) not in delivery evidence")
                continue
            self._check_metric_match("primary", dm.get("primary", {}), rec["primary"], ad_id, scope_id, warnings)
            self._check_metric_match("secondary", dm.get("secondary", {}), rec["secondary"], ad_id, scope_id, warnings)

        return ValidationResult(valid=len(errors) == 0, errors=errors, warnings=warnings)

    @staticmethod
    def _parse_json_list(raw: Any, col: str, errors: List[str]) -> List[Dict[str, Any]]:
        if isinstance(raw, list):
            return raw
        if not isinstance(raw, str):
            errors.append(f"{col} must be JSON string or list")
            return []
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as e:
            errors.append(f"Invalid JSON in {col}: {e}")
            return []
        if not isinstance(parsed, list):
            errors.append(f"{col} must decode to a JSON array")
            return []
        return parsed

    @staticmethod
    def _check_metric_match(
        kind: str,
        actual: Dict[str, Any],
        expected: Dict[str, Any],
        ad_id: str,
        scope_id: str,
        warnings: List[str],
    ) -> None:
        if actual.get("status") != expected.get("status"):
            warnings.append(
                f"{kind} status mismatch for ({ad_id}, {scope_id}): "
                f"got {actual.get('status')} vs reconstructed {expected.get('status')}"
            )
        av, ev = actual.get("value"), expected.get("value")
        if av is not None and ev is not None:
            if abs(float(av) - float(ev)) > 0.02:
                warnings.append(
                    f"{kind} value mismatch for ({ad_id}, {scope_id}): got {av} vs reconstructed {ev}"
                )
        elif (av is None) != (ev is None):
            warnings.append(
                f"{kind} null mismatch for ({ad_id}, {scope_id}): got {av} vs reconstructed {ev}"
            )
