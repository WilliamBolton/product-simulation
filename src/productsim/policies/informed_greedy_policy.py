"""Informed greedy policy: sees ProductHidden, picks highest one-step expected reward."""

from __future__ import annotations

from random import Random

from productsim.schemas.evidence import Doc
from productsim.schemas.product import ProductHidden
from productsim.schemas.state import PlannedStep, StageGateDecision, State, StopCondition, StrategyAction
from productsim.policies.base import BasePolicy
from productsim.sim.action_registry import TEMPLATE_REGISTRY
from productsim.sim.outcome_model import compute_outcome


class InformedGreedyPolicy(BasePolicy):
    name = "informed_greedy"

    def select_action(
        self,
        state: State,
        docs: list[Doc],
        rng: Random,
        hidden: ProductHidden | None = None,
    ) -> StrategyAction:
        assert hidden is not None, "InformedGreedyPolicy requires access to ProductHidden"

        # Oracle: at stage 0, "go" to enter the best indication
        best_indication_gate = None
        current_stage = state.program_tree.current_stage
        if current_stage == 0 and hidden.indication_viabilities:
            best_ind = max(
                hidden.indication_viabilities,
                key=lambda n: hidden.indication_viabilities[n] * len(hidden.indication_templates.get(n, [])),
            )
            best_indication_gate = StageGateDecision(
                gate_id="gate_stage_0",
                decision="go",
                rationale=f"Oracle: entering best indication '{best_ind}'",
                pivot_target_indication=best_ind,
            )

        available = state.program_tree.candidate_next_templates

        # Score all available actions by expected impact on conversion (drives revenue & pop_benefit)
        stage_reach = self._STAGE_REACH.get(state.program_tree.current_stage, 0.0)
        current_market = state.current_kpis.get("market_size", hidden.market_size)
        scored: list[tuple[str, float]] = []
        for tid in available:
            template = TEMPLATE_REGISTRY[tid]
            sim_rng = Random(hash((hidden.seed, state.step, tid)) & 0xFFFFFFFF)
            outcome = compute_outcome(state, template, hidden, None, sim_rng)
            # Score = expected impact on revenue + pop_benefit via conversion improvement
            new_conv = max(0.001, state.current_kpis.get("conversion_rate", 0.0) + outcome.conversion_delta)
            expected_rev = hidden.base_price * current_market * stage_reach * new_conv
            expected_pop = current_market * stage_reach * new_conv
            cost = template.cost * state.brief.budget_limit
            score = (expected_rev - cost) + expected_pop
            scored.append((tid, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        best_template = scored[0][0] if scored else "skip"

        citations = self._make_citations_from_dashboard(docs)

        # Optimal gate decision (knows true KPI trajectory)
        gate_decision = best_indication_gate or self._make_gate_decision(state, hidden, citations)

        # Plan 2-3 steps ahead using lookahead
        future_plan = self._plan_ahead(state, hidden, best_template)

        # Set stop conditions at actual risk thresholds
        stop_conditions = [
            StopCondition(
                metric="churn_rate",
                operator=">",
                threshold=round(hidden.latent_churn_risk * 3, 3),
                action_if_triggered="pivot_to_retention",
            ),
            StopCondition(
                metric="conversion_rate",
                operator="<",
                threshold=round(hidden.base_conversion * 0.5, 3),
                action_if_triggered="stop_program",
            ),
        ]

        return StrategyAction(
            action_id=self._make_action_id(),
            current_step=PlannedStep(
                template_id=best_template,
                rationale=f"Greedy: highest expected reward ({scored[0][1]:.4f})" if scored else "No actions available",
            ),
            gate_decision=gate_decision,
            future_plan=future_plan,
            stop_conditions=stop_conditions,
            citations=citations,
            parameters={},
        )

    # Stage reach factors (same as Environment._STAGE_REACH)
    _STAGE_REACH = {0: 0.0, 1: 0.01, 2: 0.05, 3: 0.2, 4: 1.0}

    def _make_gate_decision(
        self,
        state: State,
        hidden: ProductHidden,
        citations: list,
    ) -> StageGateDecision | None:
        """Truly greedy gate decision: simulate expected value of go vs stay.

        Uses hidden params to compute expected revenue and pop_benefit
        at each stage, then picks whichever gate decision yields higher
        expected value over remaining quarters.
        """
        current_stage = state.program_tree.current_stage
        remaining_quarters = state.brief.quarter_limit - state.current_quarter
        quarter_limit = state.brief.quarter_limit

        if current_stage >= 4:
            return None

        conv = state.current_kpis.get("conversion_rate", 0.0)

        # Compute expected per-quarter value at current stage vs next stage
        competitor_now = max(0.1, 1.0 - hidden.competitor_threat * (state.current_quarter / max(quarter_limit, 1)) * 0.5)

        reach_current = self._STAGE_REACH.get(current_stage, 0.0)
        reach_next = self._STAGE_REACH.get(current_stage + 1, 0.0)

        current_market = state.current_kpis.get("market_size", hidden.market_size)
        value_stay = hidden.base_price * current_market * reach_current * conv * competitor_now
        value_go = hidden.base_price * current_market * reach_next * conv * competitor_now

        # Pop benefit component
        pop_stay = current_market * reach_current * conv
        pop_go = current_market * reach_next * conv

        # Total expected value over remaining quarters (simplified)
        total_stay = (value_stay + pop_stay) * remaining_quarters
        total_go = (value_go + pop_go) * remaining_quarters

        # No-go: expected value of continuing is negative (costs exceed revenue)
        avg_cost_per_quarter = (state.brief.budget_limit - state.budget_remaining) / max(state.current_quarter, 1)
        expected_remaining_cost = avg_cost_per_quarter * remaining_quarters
        if total_go < expected_remaining_cost * 0.1 and remaining_quarters <= 3:
            return StageGateDecision(
                gate_id=f"gate_stage_{current_stage}_to_{current_stage + 1}",
                decision="no_go",
                rationale=f"Expected value too low (go={total_go:.0f} vs cost={expected_remaining_cost:.0f})",
                citations=citations[:1] if citations else [],
            )

        # Go: advancing yields higher expected value
        if total_go > total_stay:
            return StageGateDecision(
                gate_id=f"gate_stage_{current_stage}_to_{current_stage + 1}",
                decision="go",
                rationale=f"Advancing increases expected value ({total_go:.0f} > {total_stay:.0f})",
                citations=citations[:1] if citations else [],
            )

        # Stay at current stage (no gate decision)
        return None

    def _plan_ahead(
        self,
        state: State,
        hidden: ProductHidden,
        current_best: str,
    ) -> list[PlannedStep]:
        """Lookahead: score templates for next 2 steps."""
        plan: list[PlannedStep] = []

        # Simulate what state would look like after current action
        available = [
            tid for tid in TEMPLATE_REGISTRY
            if tid != current_best and tid != "skip"
        ]

        # Score top 2 templates for future
        stage_reach = self._STAGE_REACH.get(state.program_tree.current_stage + 1, 0.0)
        current_market = state.current_kpis.get("market_size", hidden.market_size)
        scored: list[tuple[str, float]] = []
        for tid in available:
            template = TEMPLATE_REGISTRY[tid]
            if template.required_stage > state.program_tree.current_stage + 1:
                continue
            sim_rng = Random(hash((hidden.seed, state.step + 1, tid)) & 0xFFFFFFFF)
            outcome = compute_outcome(state, template, hidden, None, sim_rng)
            new_conv = max(0.001, state.current_kpis.get("conversion_rate", 0.0) + outcome.conversion_delta)
            expected_rev = hidden.base_price * current_market * stage_reach * new_conv
            expected_pop = current_market * stage_reach * new_conv
            cost = template.cost * state.brief.budget_limit
            score = (expected_rev - cost) + expected_pop
            scored.append((tid, score))

        scored.sort(key=lambda x: x[1], reverse=True)

        for tid, sc in scored[:2]:
            plan.append(PlannedStep(
                template_id=tid,
                rationale=f"Lookahead expected score: {sc:.4f}",
                conditions=[f"budget_remaining > {TEMPLATE_REGISTRY[tid].cost:.2f}"],
            ))

        return plan
