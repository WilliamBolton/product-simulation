"""Evaluate policies on held-out products with percentage-based metrics."""

from __future__ import annotations

import logging
from random import Random

import numpy as np

from productsim.schemas.product import ProductBrief, ProductHidden
from productsim.schemas.state import Trajectory
from productsim.schemas.training import EvalMetrics
from productsim.data.trajectory_generator import generate_trajectory
from productsim.policies.base import BasePolicy
from productsim.sim.action_registry import ALL_TEMPLATE_IDS

logger = logging.getLogger("productsim")


def evaluate_policy(
    policy: BasePolicy,
    products: list[tuple[ProductHidden, ProductBrief]],
    seed: int = 42,
    episodes_per_product: int = 1,
) -> tuple[EvalMetrics, list[Trajectory]]:
    """Run a policy on test products and compute aggregate metrics."""
    trajectories: list[Trajectory] = []

    for idx, (hidden, brief) in enumerate(products):
        for ep in range(episodes_per_product):
            ep_seed = seed + idx * 1000 + ep
            traj = generate_trajectory(hidden, brief, policy, ep_seed)
            trajectories.append(traj)

    if not trajectories:
        return EvalMetrics(
            mean_reward=0.0, std_reward=0.0,
            pct_conversion_improvement=0.0,
            pct_churn_reduction=0.0,
            mean_final_revenue=0.0,
            mean_final_market_size=0.0,
            pct_budget_used=0.0, avg_steps=0.0,
            avg_quarters_used=0.0, time_efficiency=0.0,
            verification_pass_rate=0.0, action_diversity=0.0,
            gate_accuracy=0.0, strategy_coherence=0.0,
            mean_pop_benefit=0.0, mean_profit=0.0,
            indication_pivot_rate=0.0, mean_indications_explored=0.0,
        ), []

    rewards = [t.total_reward for t in trajectories]
    final_market_sizes = [t.final_kpis.get("market_size", 0.0) for t in trajectories]

    # Percentage-based KPI improvements
    pct_conv_improvements: list[float] = []
    pct_churn_reductions: list[float] = []
    final_revenues: list[float] = []

    for t in trajectories:
        if t.transitions:
            start_kpis = t.transitions[0].state.current_kpis
            final_kpis = t.final_kpis

            start_conv = start_kpis.get("conversion_rate", 0.01)
            final_conv = final_kpis.get("conversion_rate", 0.0)
            pct_conv_improvements.append(
                (final_conv - start_conv) / max(abs(start_conv), 0.001)
            )

            start_churn = start_kpis.get("churn_rate", 0.01)
            final_churn = final_kpis.get("churn_rate", 0.0)
            pct_churn_reductions.append(
                (start_churn - final_churn) / max(abs(start_churn), 0.001)
            )

            final_revenues.append(final_kpis.get("revenue", 0.0))

    # Budget usage
    budget_used = []
    for t in trajectories:
        if t.transitions:
            initial_budget = t.transitions[0].state.brief.budget_limit
            final_budget = t.transitions[-1].next_state.budget_remaining
            budget_used.append(1.0 - final_budget / max(initial_budget, 1.0))
        else:
            budget_used.append(0.0)

    # Steps & quarters
    avg_steps = float(np.mean([len(t.transitions) for t in trajectories]))

    quarters_used: list[float] = []
    time_efficiencies: list[float] = []
    for t in trajectories:
        if t.transitions:
            final_q = t.transitions[-1].next_state.current_quarter
            q_limit = t.transitions[0].state.brief.quarter_limit
            quarters_used.append(float(final_q))
            time_efficiencies.append(final_q / max(q_limit, 1))
        else:
            quarters_used.append(0.0)
            time_efficiencies.append(0.0)

    # Verification pass rate (citation-based proxy)
    total_steps = 0
    total_valid = 0
    for t in trajectories:
        for trans in t.transitions:
            total_steps += 1
            if trans.action.citations:
                total_valid += 1
    vpr = total_valid / max(total_steps, 1)

    # Action diversity
    all_used: set[str] = set()
    for t in trajectories:
        for trans in t.transitions:
            all_used.add(trans.action.current_step.template_id)
    diversity = len(all_used) / len(ALL_TEMPLATE_IDS)

    # Gate accuracy
    gate_accuracy = _compute_gate_accuracy(trajectories)

    # Strategy coherence
    strategy_coherence = _compute_strategy_coherence(trajectories)

    # Pop benefit and profit
    pop_benefit_vals: list[float] = []
    profit_vals: list[float] = []
    for t in trajectories:
        pop_benefit_vals.append(t.final_kpis.get("pop_benefit", 0.0))
        profit_vals.append(t.final_kpis.get("profit", 0.0))

    # Indication metrics
    indication_pivots = 0
    indications_explored_counts: list[float] = []
    for t in trajectories:
        has_pivot = False
        for trans in t.transitions:
            gd = trans.action.gate_decision
            if gd and gd.decision == "pivot" and gd.pivot_target_indication:
                has_pivot = True
                break
        if has_pivot:
            indication_pivots += 1

        # Count explored indications from final state
        if t.transitions:
            final_tree = t.transitions[-1].next_state.program_tree
            explored = sum(1 for s in final_tree.indication_stages.values() if s > 0)
            indications_explored_counts.append(float(max(explored, 1)))
        else:
            indications_explored_counts.append(1.0)

    indication_pivot_rate = indication_pivots / max(len(trajectories), 1)
    mean_indications_explored = float(np.mean(indications_explored_counts)) if indications_explored_counts else 1.0

    metrics = EvalMetrics(
        mean_reward=round(float(np.mean(rewards)), 4),
        std_reward=round(float(np.std(rewards)), 4),
        pct_conversion_improvement=round(float(np.mean(pct_conv_improvements)) if pct_conv_improvements else 0.0, 4),
        pct_churn_reduction=round(float(np.mean(pct_churn_reductions)) if pct_churn_reductions else 0.0, 4),
        mean_final_revenue=round(float(np.mean(final_revenues)) if final_revenues else 0.0, 2),
        mean_final_market_size=round(float(np.mean(final_market_sizes)), 2),
        pct_budget_used=round(float(np.mean(budget_used)), 4),
        avg_steps=round(avg_steps, 2),
        avg_quarters_used=round(float(np.mean(quarters_used)), 2),
        time_efficiency=round(float(np.mean(time_efficiencies)), 4),
        verification_pass_rate=round(vpr, 4),
        action_diversity=round(diversity, 4),
        gate_accuracy=round(gate_accuracy, 4),
        strategy_coherence=round(strategy_coherence, 4),
        mean_pop_benefit=round(float(np.mean(pop_benefit_vals)), 2),
        mean_profit=round(float(np.mean(profit_vals)), 2),
        indication_pivot_rate=round(indication_pivot_rate, 4),
        mean_indications_explored=round(mean_indications_explored, 2),
    )

    return metrics, trajectories


def _compute_gate_accuracy(trajectories: list[Trajectory]) -> float:
    """Compute fraction of gate decisions that led to good outcomes.

    - 'go' is correct if profit improved within 2 subsequent steps
    - 'no_go' is correct if final profit <= profit at decision point
    - 'pivot' is correct if profit improved after pivoting
    """
    total_gates = 0
    correct_gates = 0

    for t in trajectories:
        for i, trans in enumerate(t.transitions):
            gd = trans.action.gate_decision
            if gd is None:
                continue

            total_gates += 1
            profit_at_decision = trans.state.current_kpis.get("profit", 0.0)

            if gd.decision == "go":
                # Check if profit improved in next 2 steps
                future_profit = profit_at_decision
                for j in range(i + 1, min(i + 3, len(t.transitions))):
                    future_profit = t.transitions[j].next_state.current_kpis.get("profit", 0.0)
                if future_profit > profit_at_decision:
                    correct_gates += 1

            elif gd.decision == "no_go":
                # Correct if final profit is not better (terminating was right)
                final_profit = t.final_kpis.get("profit", 0.0)
                if final_profit <= profit_at_decision + 1000:
                    correct_gates += 1

            elif gd.decision == "pivot":
                # Correct if profit improved after pivot
                future_profit = profit_at_decision
                for j in range(i + 1, min(i + 4, len(t.transitions))):
                    future_profit = t.transitions[j].next_state.current_kpis.get("profit", 0.0)
                if future_profit > profit_at_decision:
                    correct_gates += 1

    return correct_gates / max(total_gates, 1)


def _compute_strategy_coherence(trajectories: list[Trajectory]) -> float:
    """Compute fraction of steps where current action was in the prior future plan."""
    total_steps = 0
    coherent_steps = 0

    for t in trajectories:
        previous_plan_ids: list[str] = []

        for trans in t.transitions:
            current_tid = trans.action.current_step.template_id

            if previous_plan_ids:
                total_steps += 1
                if current_tid in previous_plan_ids:
                    coherent_steps += 1

            # Update for next iteration
            previous_plan_ids = [ps.template_id for ps in trans.action.future_plan]

    return coherent_steps / max(total_steps, 1)
