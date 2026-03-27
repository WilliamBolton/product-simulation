"""Verifier: grounding checks + rule compliance."""

from __future__ import annotations

from productsim.schemas.evidence import Citation, Doc
from productsim.schemas.state import State, StrategyAction
from productsim.schemas.training import VerificationResult
from productsim.sim.action_registry import TEMPLATE_REGISTRY, ActionCategory


def check_grounding(action: StrategyAction, docs: dict[str, Doc]) -> list[dict[str, str]]:
    """Check that every citation in the action correctly references evidence docs."""
    errors: list[dict[str, str]] = []

    for citation in action.citations:
        # Check 1: doc_id exists
        if citation.doc_id not in docs:
            errors.append({
                "type": "doc_not_found",
                "detail": f"Citation references doc '{citation.doc_id}' which is not available",
                "citation_field": citation.field_path,
            })
            continue

        doc = docs[citation.doc_id]

        # Check 2: offsets are in range
        if citation.start_char < 0 or citation.end_char > len(doc.text) or citation.start_char >= citation.end_char:
            errors.append({
                "type": "offset_out_of_range",
                "detail": f"Span [{citation.start_char}:{citation.end_char}] out of range for doc length {len(doc.text)}",
                "citation_field": citation.field_path,
            })
            continue

        # Check 3: extracted text matches
        actual_text = doc.text[citation.start_char:citation.end_char]
        if actual_text != citation.quoted_text:
            errors.append({
                "type": "text_mismatch",
                "detail": f"Expected '{citation.quoted_text}' at [{citation.start_char}:{citation.end_char}], found '{actual_text}'",
                "citation_field": citation.field_path,
            })
            continue

        # Check 4: span matches a registered span in the doc
        matching = [
            s for s in doc.spans
            if s.start == citation.start_char and s.end == citation.end_char
        ]
        if not matching:
            errors.append({
                "type": "span_not_registered",
                "detail": f"Span [{citation.start_char}:{citation.end_char}] is valid text but not a registered evidence span",
                "citation_field": citation.field_path,
            })

    return errors


def check_rules(
    state: State,
    action: StrategyAction,
) -> list[dict[str, str]]:
    """Check rule compliance for a strategy action."""
    violations: list[dict[str, str]] = []

    template_id = action.current_step.template_id
    template = TEMPLATE_REGISTRY.get(template_id)
    if template is None:
        violations.append({
            "rule": "unknown_template",
            "detail": f"Template '{template_id}' not found in registry",
            "severity": "error",
        })
        return violations

    # Rule 1: Template must be in candidate list
    if template_id not in state.program_tree.candidate_next_templates:
        violations.append({
            "rule": "template_not_available",
            "detail": f"Template '{template_id}' not in candidate_next_templates",
            "severity": "error",
        })

    # Rule 2: Budget sufficiency
    cost = template.cost * state.brief.budget_limit
    if cost > state.budget_remaining:
        violations.append({
            "rule": "budget_exceeded",
            "detail": f"Action costs ${cost:.2f} but only ${state.budget_remaining:.2f} remaining",
            "severity": "error",
        })

    # Rule 3: Stage requirement
    current_stage = state.program_tree.current_stage
    if template.required_stage > current_stage:
        violations.append({
            "rule": "stage_not_reached",
            "detail": f"Requires stage {template.required_stage}, current is {current_stage}",
            "severity": "error",
        })

    # Rule 4: Prerequisites
    for prereq in template.prerequisites:
        if prereq not in state.actions_taken:
            violations.append({
                "rule": "prerequisite_missing",
                "detail": f"Requires '{prereq}' but it has not been applied",
                "severity": "error",
            })

    # Rule 5: Incompatibility
    for incompat in template.incompatible_with:
        if incompat in state.actions_taken:
            violations.append({
                "rule": "incompatible_action",
                "detail": f"Incompatible with previously applied '{incompat}'",
                "severity": "error",
            })

    # Rule 6: At least one citation
    if len(action.citations) == 0:
        violations.append({
            "rule": "no_citations",
            "detail": "Action has no citations to evidence documents",
            "severity": "error",
        })

    # Rule 7: Quarter limit
    quarter_limit = state.constraints.get("quarter_limit", state.brief.quarter_limit)
    if state.current_quarter >= quarter_limit:
        violations.append({
            "rule": "quarter_limit_exceeded",
            "detail": f"Quarter {state.current_quarter} >= limit {quarter_limit}",
            "severity": "error",
        })

    # Rule 8: Time feasibility of future plan
    if action.future_plan:
        total_future_quarters = sum(
            TEMPLATE_REGISTRY.get(ps.template_id, template).duration_quarters
            for ps in action.future_plan
            if ps.template_id in TEMPLATE_REGISTRY
        )
        remaining_quarters = quarter_limit - state.current_quarter - template.duration_quarters
        if total_future_quarters > remaining_quarters:
            violations.append({
                "rule": "future_plan_exceeds_time",
                "detail": f"Future plan needs {total_future_quarters}Q but only {remaining_quarters}Q remain",
                "severity": "warning",
            })

    # Rule 9: Stop conditions must reference valid KPIs
    valid_kpis = {"conversion_rate", "churn_rate", "revenue", "market_size", "pop_benefit", "profit"}
    for sc in action.stop_conditions:
        if sc.metric not in valid_kpis:
            violations.append({
                "rule": "invalid_stop_condition_metric",
                "detail": f"Stop condition metric '{sc.metric}' not a valid KPI",
                "severity": "warning",
            })

    # Rule 10: pivot_target_indication must be a valid indication name
    if action.gate_decision and action.gate_decision.pivot_target_indication:
        target = action.gate_decision.pivot_target_indication
        if state.brief.indication_names and target not in state.brief.indication_names:
            violations.append({
                "rule": "invalid_pivot_target_indication",
                "detail": f"Pivot target indication '{target}' not in {state.brief.indication_names}",
                "severity": "error",
            })

    # Rule 11: pivot is invalid at stage 0 (no indication to pivot away from)
    if action.gate_decision and action.gate_decision.decision == "pivot" and current_stage == 0:
        violations.append({
            "rule": "pivot_at_stage_0",
            "detail": "Cannot pivot at stage 0 — stage 0 is indication-independent",
            "severity": "error",
        })

    # Rule 12: pivot_target_stage must be in [1, current_stage-1] if set
    if (
        action.gate_decision
        and action.gate_decision.decision == "pivot"
        and action.gate_decision.pivot_target_stage is not None
        and current_stage > 0
    ):
        target_stage = action.gate_decision.pivot_target_stage
        if target_stage < 1 or target_stage >= current_stage:
            violations.append({
                "rule": "invalid_pivot_target_stage",
                "detail": f"Pivot target stage {target_stage} must be in [1, {current_stage - 1}]",
                "severity": "warning",
            })

    return violations


def verify_step(
    state: State,
    action: StrategyAction,
    docs: dict[str, Doc],
) -> VerificationResult:
    """Run all verification checks on a single step."""
    grounding_errors = check_grounding(action, docs)
    rule_violations = check_rules(state, action)

    error_count = len(grounding_errors) + sum(
        1 for v in rule_violations if v.get("severity") == "error"
    )
    is_valid = error_count == 0

    parts: list[str] = []
    if grounding_errors:
        parts.append(f"{len(grounding_errors)} grounding errors")
    errors = [v for v in rule_violations if v.get("severity") == "error"]
    warnings = [v for v in rule_violations if v.get("severity") == "warning"]
    if errors:
        parts.append(f"{len(errors)} rule errors")
    if warnings:
        parts.append(f"{len(warnings)} rule warnings")

    summary = "PASS" if is_valid else "FAIL: " + ", ".join(parts)

    return VerificationResult(
        step=state.step,
        grounding_errors=grounding_errors,
        rule_violations=rule_violations,
        is_valid=is_valid,
        summary=summary,
    )
