"""Deterministic evidence retrieval and metric reconstruction with strict as_of filtering."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import math
from typing import Any, Dict, List, Optional, Set

from data_loader import DatasetLoader


PARTIAL_WINDOW_KEYWORDS = (
    "partial export",
    "final day is incomplete",
    "provisional",
    "dashboard placeholder",
    "rolling",
)


def _is_partial_measurement(defn: Optional[str]) -> bool:
    if not defn:
        return False
    low = defn.lower()
    return any(k in low for k in PARTIAL_WINDOW_KEYWORDS)


def compute_reservation_projection(
    reservation_price_usd: Optional[float],
    historical_spend_usd: Optional[float],
    historical_qualifying_outcomes: Optional[int],
    signed_contribution_usd: Optional[float],
    incentive_cost_usd: Optional[float],
) -> Dict[str, Any]:
    """Deterministically project reservation outcomes and net value.

    Formula:
      projected_outcomes = floor(reservation_price_usd * (historical_qualifying_outcomes / historical_spend_usd))
      projected_net_value_usd = projected_outcomes * (signed_contribution_usd - incentive_cost_usd) - reservation_price_usd
    Returns status='unavailable' with None values if any required input is missing.
    """
    if (
        reservation_price_usd is None
        or historical_spend_usd is None
        or historical_spend_usd <= 0
        or historical_qualifying_outcomes is None
        or signed_contribution_usd is None
    ):
        return {
            "status": "unavailable",
            "projected_outcomes": None,
            "projected_net_value_usd": None,
        }
    inc = incentive_cost_usd or 0.0
    rate_per_dollar = historical_qualifying_outcomes / historical_spend_usd
    projected_outcomes = math.floor(reservation_price_usd * rate_per_dollar)
    projected_net_value = round(
        projected_outcomes * (signed_contribution_usd - inc) - reservation_price_usd,
        2,
    )
    return {
        "status": "projected",
        "projected_outcomes": projected_outcomes,
        "projected_net_value_usd": projected_net_value,
    }


def _to_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    return float(val)


def _eval_secondary_limit(
    value: Optional[float],
    operator: str,
    limit: float,
) -> Optional[bool]:
    if value is None:
        return None
    if operator == "<=":
        return value <= limit
    if operator == ">=":
        return value >= limit
    raise ValueError(f"Unsupported secondary_operator: {operator}")


@dataclass
class EvidenceBundle:
    case_id: str
    campaign_id: str
    as_of: str
    decision_deadline: str
    budget_usd: float
    objective: str
    success_event: str
    outcome_value_usd: Optional[float]
    incentive_cost_usd: Optional[float]
    secondary_metric: str
    secondary_operator: str
    secondary_limit_pct: float
    brief: Optional[Dict[str, str]]
    scopes: Dict[str, Dict[str, Any]]
    ads: Dict[str, Dict[str, Any]]
    deliveries: List[Dict[str, Any]]
    outcome_reports: List[Dict[str, Any]]
    secondary_reports: List[Dict[str, Any]]
    ad_limits: List[Dict[str, Any]]
    active_ad_limits: Dict[tuple[str, str], Dict[str, Any]]
    ab_tests: Dict[str, Dict[str, Any]]
    video_segments: List[Dict[str, Any]]
    ad_scope_metrics: List[Dict[str, Any]]
    peer_ads: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    peer_deliveries: List[Dict[str, Any]] = field(default_factory=list)
    peer_scopes: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    peer_outcome_reports: List[Dict[str, Any]] = field(default_factory=list)
    peer_secondary_reports: List[Dict[str, Any]] = field(default_factory=list)
    peer_video_segments: List[Dict[str, Any]] = field(default_factory=list)
    valid_source_ids: Set[str] = field(default_factory=set)


class EvidenceRetriever:
    """Retrieves all evidence visible on or before as_of and reconstructs metrics."""

    def __init__(self, loader: DatasetLoader) -> None:
        self.loader = loader

    def retrieve(self, request: Dict[str, str]) -> EvidenceBundle:
        case_id = request["case_id"]
        campaign_id = request["campaign_id"]
        as_of = request["as_of"]
        decision_deadline = request["decision_deadline"]
        budget_usd = float(request["budget_usd"])
        objective = request["objective"]
        success_event = request["success_event"]
        outcome_value_usd = _to_float(request.get("outcome_value_usd"))
        incentive_cost_usd = _to_float(request.get("incentive_cost_usd"))
        secondary_metric = request["secondary_metric"]
        secondary_operator = request["secondary_operator"]
        secondary_limit_pct = float(request["secondary_limit_pct"])

        brief = self.loader.get_campaign_brief(campaign_id)

        scope_rows = self.loader.query_sqlite(
            "case_scopes.sqlite",
            "SELECT * FROM case_scopes WHERE case_id = ?",
            (case_id,),
        )
        scopes = {r["scope_id"]: r for r in scope_rows}
        scope_ids = list(scopes.keys())

        deliveries: List[Dict[str, Any]] = []
        ad_limits: List[Dict[str, Any]] = []
        if scope_ids:
            ph = ",".join("?" for _ in scope_ids)
            deliveries = self.loader.query_sqlite(
                "delivery_report.sqlite",
                f"SELECT * FROM delivery_report WHERE scope_id IN ({ph}) AND delivery_date <= ?",
                (*scope_ids, as_of),
            )
            ad_limits = self.loader.query_sqlite(
                "ad_limits.sqlite",
                f"SELECT * FROM ad_limits WHERE scope_id IN ({ph}) AND reported_on <= ? AND effective_on <= ?",
                (*scope_ids, as_of, as_of),
            )

        # Keep latest effective limit per (scope_id, ad_id)
        active_ad_limits: Dict[tuple[str, str], Dict[str, Any]] = {}
        for lim in sorted(ad_limits, key=lambda r: (r["effective_on"], r["reported_on"], r["limit_id"])):
            active_ad_limits[(lim["scope_id"], lim["ad_id"])] = lim

        ad_ids = sorted({d["ad_id"] for d in deliveries} | {l["ad_id"] for l in ad_limits})
        ads: Dict[str, Dict[str, Any]] = {}
        if ad_ids:
            ph = ",".join("?" for _ in ad_ids)
            ad_rows = self.loader.query_sqlite(
                "ads.sqlite",
                f"SELECT * FROM ads WHERE ad_id IN ({ph})",
                tuple(ad_ids),
            )
            ads = {r["ad_id"]: r for r in ad_rows}

        delivery_ids = [d["delivery_id"] for d in deliveries]
        outcome_reports: List[Dict[str, Any]] = []
        secondary_reports: List[Dict[str, Any]] = []
        ab_rows: List[Dict[str, Any]] = []
        video_segments: List[Dict[str, Any]] = []

        if delivery_ids:
            ph = ",".join("?" for _ in delivery_ids)
            outcome_reports = self.loader.query_sqlite(
                "outcome_reports.sqlite",
                f"SELECT * FROM outcome_reports WHERE delivery_id IN ({ph}) AND reported_on <= ?",
                (*delivery_ids, as_of),
            )
            secondary_reports = self.loader.query_sqlite(
                "secondary_reports.sqlite",
                f"SELECT * FROM secondary_reports WHERE delivery_id IN ({ph}) AND reported_on <= ?",
                (*delivery_ids, as_of),
            )
            ab_rows = self.loader.query_sqlite(
                "ab_tests.sqlite",
                f"SELECT * FROM ab_tests WHERE delivery_id IN ({ph}) AND reported_on <= ?",
                (*delivery_ids, as_of),
            )
            video_segments = self.loader.query_sqlite(
                "video_segment_metrics.sqlite",
                f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({ph}) AND reported_on <= ?",
                (*delivery_ids, as_of),
            )

        ab_tests = self._build_ab_tests(
            ab_rows, deliveries, outcome_reports, secondary_reports,
            success_event, secondary_metric, secondary_operator, secondary_limit_pct, as_of,
        )

        ad_scope_metrics = self._build_ad_scope_metrics(
            deliveries=deliveries,
            ads=ads,
            scopes=scopes,
            outcome_reports=outcome_reports,
            secondary_reports=secondary_reports,
            objective=objective,
            success_event=success_event,
            outcome_value_usd=outcome_value_usd,
            incentive_cost_usd=incentive_cost_usd,
            secondary_metric=secondary_metric,
            secondary_operator=secondary_operator,
            secondary_limit_pct=secondary_limit_pct,
            as_of=as_of,
        )

        # Retrieve peer ads linked to this campaign_id (their scopes have case_id IS NULL)
        peer_ad_rows = self.loader.query_sqlite(
            "ads.sqlite",
            "SELECT * FROM ads WHERE campaign_id = ? AND ad_source = 'peer'",
            (campaign_id,),
        )
        peer_ads = {r["ad_id"]: r for r in peer_ad_rows}
        peer_deliveries: List[Dict[str, Any]] = []
        peer_scopes: Dict[str, Dict[str, Any]] = {}
        peer_outcome_reports: List[Dict[str, Any]] = []
        peer_secondary_reports: List[Dict[str, Any]] = []
        peer_video_segments: List[Dict[str, Any]] = []

        if peer_ads:
            p_ph = ",".join("?" for _ in peer_ads)
            peer_deliveries = self.loader.query_sqlite(
                "delivery_report.sqlite",
                f"SELECT * FROM delivery_report WHERE ad_id IN ({p_ph}) AND delivery_date <= ?",
                (*peer_ads.keys(), as_of),
            )
            p_scope_ids = sorted({d["scope_id"] for d in peer_deliveries})
            if p_scope_ids:
                ps_ph = ",".join("?" for _ in p_scope_ids)
                for sr in self.loader.query_sqlite(
                    "case_scopes.sqlite",
                    f"SELECT * FROM case_scopes WHERE scope_id IN ({ps_ph})",
                    tuple(p_scope_ids),
                ):
                    peer_scopes[sr["scope_id"]] = sr
            p_deliv_ids = [d["delivery_id"] for d in peer_deliveries]
            if p_deliv_ids:
                pd_ph = ",".join("?" for _ in p_deliv_ids)
                peer_outcome_reports = self.loader.query_sqlite(
                    "outcome_reports.sqlite",
                    f"SELECT * FROM outcome_reports WHERE delivery_id IN ({pd_ph}) AND reported_on <= ?",
                    (*p_deliv_ids, as_of),
                )
                peer_secondary_reports = self.loader.query_sqlite(
                    "secondary_reports.sqlite",
                    f"SELECT * FROM secondary_reports WHERE delivery_id IN ({pd_ph}) AND reported_on <= ?",
                    (*p_deliv_ids, as_of),
                )
                peer_video_segments = self.loader.query_sqlite(
                    "video_segment_metrics.sqlite",
                    f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({pd_ph}) AND reported_on <= ?",
                    (*p_deliv_ids, as_of),
                )

        valid_source_ids: Set[str] = {case_id, campaign_id}
        valid_source_ids.update(scopes.keys())
        valid_source_ids.update(ads.keys())
        valid_source_ids.update(d["delivery_id"] for d in deliveries)
        valid_source_ids.update(o["report_id"] for o in outcome_reports)
        valid_source_ids.update(s["report_id"] for s in secondary_reports)
        valid_source_ids.update(l["limit_id"] for l in ad_limits)
        valid_source_ids.update(ab_tests.keys())
        valid_source_ids.update(v["segment_report_id"] for v in video_segments)
        valid_source_ids.update(peer_ads.keys())
        valid_source_ids.update(peer_scopes.keys())
        valid_source_ids.update(d["delivery_id"] for d in peer_deliveries)
        valid_source_ids.update(o["report_id"] for o in peer_outcome_reports)
        valid_source_ids.update(s["report_id"] for s in peer_secondary_reports)
        valid_source_ids.update(v["segment_report_id"] for v in peer_video_segments)

        return EvidenceBundle(
            case_id=case_id,
            campaign_id=campaign_id,
            as_of=as_of,
            decision_deadline=decision_deadline,
            budget_usd=budget_usd,
            objective=objective,
            success_event=success_event,
            outcome_value_usd=outcome_value_usd,
            incentive_cost_usd=incentive_cost_usd,
            secondary_metric=secondary_metric,
            secondary_operator=secondary_operator,
            secondary_limit_pct=secondary_limit_pct,
            brief=brief,
            scopes=scopes,
            ads=ads,
            deliveries=deliveries,
            outcome_reports=outcome_reports,
            secondary_reports=secondary_reports,
            ad_limits=ad_limits,
            active_ad_limits=active_ad_limits,
            ab_tests=ab_tests,
            video_segments=video_segments,
            ad_scope_metrics=ad_scope_metrics,
            peer_ads=peer_ads,
            peer_deliveries=peer_deliveries,
            peer_scopes=peer_scopes,
            peer_outcome_reports=peer_outcome_reports,
            peer_secondary_reports=peer_secondary_reports,
            peer_video_segments=peer_video_segments,
            valid_source_ids=valid_source_ids,
        )

    def _build_ad_scope_metrics(
        self,
        deliveries: List[Dict[str, Any]],
        ads: Dict[str, Dict[str, Any]],
        scopes: Dict[str, Dict[str, Any]],
        outcome_reports: List[Dict[str, Any]],
        secondary_reports: List[Dict[str, Any]],
        objective: str,
        success_event: str,
        outcome_value_usd: Optional[float],
        incentive_cost_usd: Optional[float],
        secondary_metric: str,
        secondary_operator: str,
        secondary_limit_pct: float,
        as_of: str,
    ) -> List[Dict[str, Any]]:
        outcomes_by_deliv: Dict[str, Dict[tuple[str, str], Dict[str, Any]]] = defaultdict(dict)
        for o in sorted(outcome_reports, key=lambda r: (r["reported_on"], r["report_id"])):
            if o["stage"] == "outcome" and o["event"] == success_event:
                outcomes_by_deliv[o["delivery_id"]][(o["event"], o["stage"])] = o

        sec_by_deliv: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
        for s in sorted(secondary_reports, key=lambda r: (r["reported_on"], r["report_id"])):
            if s["metric"] == secondary_metric:
                sec_by_deliv[s["delivery_id"]][s["metric"]] = s

        deliv_dates = {d["delivery_id"]: d["delivery_date"] for d in deliveries}

        grouped: Dict[tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        for d in deliveries:
            grouped[(d["ad_id"], d["scope_id"])].append(d)

        results: List[Dict[str, Any]] = []
        for (ad_id, scope_id), d_list in sorted(grouped.items()):
            ad_info = ads.get(ad_id, {})
            scope_info = scopes.get(scope_id, {})
            spend_usd = sum(float(d["spend_usd"] or 0.0) for d in d_list)
            d_ids = [d["delivery_id"] for d in d_list]

            # Outcome aggregation (latest report per delivery_id, event, stage)
            rel_outcomes = [o for did in d_ids for o in outcomes_by_deliv[did].values()]
            if not rel_outcomes:
                outcome_status = "unavailable"
                qualifying_outcomes: Optional[int] = None
            elif any(
                o["count"] is None or (o["settles_on"] and o["settles_on"] > as_of)
                for o in rel_outcomes
            ):
                outcome_status = "pending"
                qualifying_outcomes = None
            elif any(_is_partial_measurement(o.get("measurement_definition")) for o in rel_outcomes):
                outcome_status = "partial_window"
                qualifying_outcomes = sum(int(o["count"]) for o in rel_outcomes)
            else:
                outcome_status = "confirmed"
                qualifying_outcomes = sum(int(o["count"]) for o in rel_outcomes)

            # Primary metric calculation
            primary = self._compute_primary(
                objective=objective,
                spend_usd=spend_usd,
                qualifying_outcomes=qualifying_outcomes,
                outcome_status=outcome_status,
                outcome_value_usd=outcome_value_usd,
                incentive_cost_usd=incentive_cost_usd,
            )

            # Secondary metric aggregation (latest report per delivery_id, metric)
            rel_sec = [s for did in d_ids for s in sec_by_deliv[did].values()]
            secondary = self._compute_secondary(
                rel_sec=rel_sec,
                deliv_dates=deliv_dates,
                secondary_metric=secondary_metric,
                secondary_operator=secondary_operator,
                secondary_limit_pct=secondary_limit_pct,
                as_of=as_of,
            )

            results.append({
                "ad_variant_id": ad_id,
                "ad_source": ad_info.get("ad_source"),
                "scope": {"scope_id": scope_id},
                "eligible": scope_info.get("eligible"),
                "delivery_ids": d_ids,
                "spend_usd": round(spend_usd, 2),
                "qualifying_outcomes": qualifying_outcomes,
                "primary": primary,
                "secondary": secondary,
            })
        return results

    @staticmethod
    def _compute_primary(
        objective: str,
        spend_usd: float,
        qualifying_outcomes: Optional[int],
        outcome_status: str,
        outcome_value_usd: Optional[float],
        incentive_cost_usd: Optional[float],
    ) -> Dict[str, Any]:
        if outcome_status not in ("confirmed", "partial_window") or qualifying_outcomes is None:
            unit = "count" if objective == "max_confirmed_outcomes" else "USD"
            return {"name": objective, "value": None, "unit": unit, "status": outcome_status}

        if objective == "cost_per_outcome":
            if qualifying_outcomes <= 0:
                return {"name": objective, "value": None, "unit": "USD", "status": "unavailable"}
            return {
                "name": objective,
                "value": round(spend_usd / qualifying_outcomes, 2),
                "unit": "USD",
                "status": outcome_status,
            }
        if objective == "max_confirmed_outcomes":
            return {
                "name": objective,
                "value": qualifying_outcomes,
                "unit": "count",
                "status": outcome_status,
            }
        if objective == "net_value":
            if outcome_value_usd is None:
                return {"name": objective, "value": None, "unit": "USD", "status": "unavailable"}
            inc = incentive_cost_usd or 0.0
            val = qualifying_outcomes * (outcome_value_usd - inc) - spend_usd
            return {
                "name": objective,
                "value": round(val, 2),
                "unit": "USD",
                "status": outcome_status,
            }
        raise ValueError(f"Unsupported objective: {objective}")

    @staticmethod
    def _compute_secondary(
        rel_sec: List[Dict[str, Any]],
        deliv_dates: Dict[str, str],
        secondary_metric: str,
        secondary_operator: str,
        secondary_limit_pct: float,
        as_of: str,
    ) -> Dict[str, Any]:
        base = {
            "name": secondary_metric,
            "value": None,
            "unit": "percent",
            "status": "unavailable",
            "operator": secondary_operator,
            "limit": secondary_limit_pct,
            "meets_limit": None,
        }
        if not rel_sec:
            return base
        if any(
            s["numerator"] is None
            or s["denominator"] is None
            or (s["settles_on"] and s["settles_on"] > as_of)
            for s in rel_sec
        ):
            base["status"] = "pending"
            return base

        num = sum(int(s["numerator"]) for s in rel_sec)
        den = sum(int(s["denominator"]) for s in rel_sec)
        if den <= 0:
            base["status"] = "unavailable"
            return base

        # Check if any secondary report window has not completed by as_of
        as_of_dt = datetime.strptime(as_of, "%Y-%m-%d").date()
        is_partial = False
        for s in rel_sec:
            w = s.get("window_days")
            dd = deliv_dates.get(s["delivery_id"])
            if w and dd:
                dd_dt = datetime.strptime(dd, "%Y-%m-%d").date()
                if dd_dt + timedelta(days=int(w)) > as_of_dt:
                    is_partial = True
                    break

        val = round(100.0 * num / den, 2)
        base["value"] = val
        if is_partial:
            base["status"] = "partial_window"
            base["meets_limit"] = None
        else:
            base["status"] = "confirmed"
            base["meets_limit"] = _eval_secondary_limit(val, secondary_operator, secondary_limit_pct)
        return base

    def _build_ab_tests(
        self,
        ab_rows: List[Dict[str, Any]],
        deliveries: List[Dict[str, Any]],
        outcome_reports: List[Dict[str, Any]],
        secondary_reports: List[Dict[str, Any]],
        success_event: str,
        secondary_metric: str,
        secondary_operator: str,
        secondary_limit_pct: float,
        as_of: str,
    ) -> Dict[str, Dict[str, Any]]:
        deliv_map = {d["delivery_id"]: d for d in deliveries}
        deliv_map_dates = {d["delivery_id"]: d["delivery_date"] for d in deliveries}
        by_comp: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
        for r in ab_rows:
            by_comp[r["comparison_id"]][r["arm_id"]].append(r)

        tests: Dict[str, Dict[str, Any]] = {}
        for comp_id, arms_dict in sorted(by_comp.items()):
            arms_summary: Dict[str, Any] = {}
            for arm_id, rows in sorted(arms_dict.items()):
                d_ids = [r["delivery_id"] for r in rows]
                spend = sum(float(deliv_map[d]["spend_usd"] or 0.0) for d in d_ids if d in deliv_map)
                outs = [
                    o for o in outcome_reports
                    if o["delivery_id"] in d_ids and o["stage"] == "outcome" and o["event"] == success_event
                ]
                if not outs:
                    q_out = None
                elif any(o["count"] is None or (o["settles_on"] and o["settles_on"] > as_of) for o in outs):
                    q_out = None
                else:
                    q_out = sum(int(o["count"]) for o in outs)

                secs = [
                    s for s in secondary_reports
                    if s["delivery_id"] in d_ids and s["metric"] == secondary_metric
                ]
                sec_summary = self._compute_secondary(
                    secs, deliv_map_dates, secondary_metric, secondary_operator, secondary_limit_pct, as_of
                )
                arms_summary[arm_id] = {
                    "delivery_ids": d_ids,
                    "spend_usd": round(spend, 2),
                    "qualifying_outcomes": q_out,
                    "secondary": sec_summary,
                    "changed_element": rows[0]["changed_element"],
                    "held_fixed": rows[0]["held_fixed"],
                    "assignment_method": rows[0]["assignment_method"],
                    "reported_on": rows[0]["reported_on"],
                }
            tests[comp_id] = {"comparison_id": comp_id, "arms": arms_summary}
        return tests
