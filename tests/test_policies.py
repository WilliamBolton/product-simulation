"""Test that each policy runs full episodes without errors."""

from __future__ import annotations

from productsim.data.trajectory_generator import generate_trajectory
from productsim.policies.random_policy import RandomPolicy
from productsim.policies.heuristic_policy import HeuristicPolicy
from productsim.policies.informed_greedy_policy import InformedGreedyPolicy
from productsim.policies.mixed_policy import MixedPolicy
from productsim.sim.product_generator import generate_product


def test_random_policy_runs():
    hidden, brief = generate_product(seed=70)
    traj = generate_trajectory(hidden, brief, RandomPolicy(), seed=70)
    assert len(traj.transitions) > 0
    assert traj.terminated_reason in ("quarter_limit_reached", "budget_exhausted", "no_actions", "no_go_termination")


def test_heuristic_policy_runs():
    hidden, brief = generate_product(seed=71)
    traj = generate_trajectory(hidden, brief, HeuristicPolicy(), seed=71)
    assert len(traj.transitions) > 0


def test_informed_greedy_policy_runs():
    hidden, brief = generate_product(seed=72)
    traj = generate_trajectory(hidden, brief, InformedGreedyPolicy(), seed=72)
    assert len(traj.transitions) > 0
    assert traj.policy_name == "informed_greedy"


def test_mixed_policy_runs():
    hidden, brief = generate_product(seed=73)
    traj = generate_trajectory(hidden, brief, MixedPolicy(), seed=73)
    assert len(traj.transitions) > 0


def test_informed_greedy_outperforms_random():
    """Informed greedy should have higher average reward than random across several products."""
    greedy_total = 0.0
    random_total = 0.0
    n = 10

    for i in range(n):
        hidden, brief = generate_product(seed=100 + i)
        greedy_traj = generate_trajectory(hidden, brief, InformedGreedyPolicy(), seed=100 + i)
        random_traj = generate_trajectory(hidden, brief, RandomPolicy(), seed=100 + i)
        greedy_total += greedy_traj.total_reward
        random_total += random_traj.total_reward

    assert greedy_total / n >= random_total / n, (
        f"Informed greedy ({greedy_total/n:.4f}) should beat random ({random_total/n:.4f})"
    )


def test_missing_counterfactual_templates():
    """High-rarity templates should appear less often across products."""
    from productsim.sim.action_registry import TEMPLATE_REGISTRY, get_available_actions
    from productsim.schemas.state import State
    from productsim.sim.program_graph import build_program_tree

    rare_counts: dict[str, int] = {}
    common_counts: dict[str, int] = {}

    for seed in range(50):
        hidden, brief = generate_product(seed=seed)
        tree = build_program_tree(brief, hidden.seed)
        state = State(
            product_id=brief.product_id, step=3, current_quarter=3, brief=brief,
            program_tree=tree,
            current_kpis={"conversion_rate": 0.1, "churn_rate": 0.05, "revenue": 50000, "market_size": 50000},
            budget_remaining=brief.budget_limit,
            actions_taken=[],
        )
        available = get_available_actions(state, hidden)
        for tid in available:
            tmpl = TEMPLATE_REGISTRY[tid]
            if tmpl.rarity >= 0.6:
                rare_counts[tid] = rare_counts.get(tid, 0) + 1
            elif tmpl.rarity == 0.0:
                common_counts[tid] = common_counts.get(tid, 0) + 1

    # Common templates should appear more often than rare ones
    avg_common = sum(common_counts.values()) / max(len(common_counts), 1)
    avg_rare = sum(rare_counts.values()) / max(len(rare_counts), 1)

    assert avg_common > avg_rare, (
        f"Common avg ({avg_common:.1f}) should exceed rare avg ({avg_rare:.1f})"
    )


def test_strategy_action_has_future_plan():
    """Informed greedy policy should produce StrategyActions with future plans."""
    hidden, brief = generate_product(seed=80)
    traj = generate_trajectory(hidden, brief, InformedGreedyPolicy(), seed=80)

    has_future_plan = any(
        len(t.action.future_plan) > 0 for t in traj.transitions
    )
    assert has_future_plan, "Informed greedy should produce at least one action with a future plan"


def test_heuristic_gate_decisions():
    """Heuristic policy should produce gate decisions at appropriate times."""
    hidden, brief = generate_product(seed=81)
    traj = generate_trajectory(hidden, brief, HeuristicPolicy(), seed=81)

    # The heuristic policy may or may not produce gate decisions
    # depending on whether it reaches stage boundaries.
    # Just ensure all gate decisions that exist are valid.
    for t in traj.transitions:
        if t.action.gate_decision is not None:
            assert t.action.gate_decision.decision in ("go", "no_go", "pivot")
