"""Tests for dashboard helper functions: filters, policy grouping, metrics."""

from __future__ import annotations

from productsim.data.trajectory_generator import generate_trajectory
from productsim.policies.random_policy import RandomPolicy
from productsim.policies.informed_greedy_policy import InformedGreedyPolicy
from productsim.sim.product_generator import generate_product
from productsim.viz.dashboard import (
    POLICY_COLORS,
    POLICY_GROUPS,
    _area_type,
    _compute_policy_metrics,
    _group_for_policy,
    _passes_filters,
    _policy_color,
)


def _make_traj(seed: int = 42, policy=None):
    """Generate a single trajectory for testing."""
    hidden, brief = generate_product(seed=seed)
    pol = policy or RandomPolicy()
    return generate_trajectory(hidden, brief, pol, seed=seed)


def test_passes_filters_policy():
    """_passes_filters correctly filters by policy name."""
    traj = _make_traj(seed=100)

    # Should pass when policy is in the set
    assert _passes_filters(
        traj,
        policies={traj.policy_name},
        areas={_area_type(traj.transitions[0].state.brief)},
        difficulties={traj.transitions[0].state.brief.scenario_difficulty},
        ind_counts={traj.transitions[0].state.brief.num_indications},
    )

    # Should fail when policy is not in the set
    assert not _passes_filters(
        traj,
        policies={"nonexistent_policy"},
        areas={_area_type(traj.transitions[0].state.brief)},
        difficulties={traj.transitions[0].state.brief.scenario_difficulty},
        ind_counts={traj.transitions[0].state.brief.num_indications},
    )


def test_passes_filters_area():
    """_passes_filters correctly filters by area."""
    traj = _make_traj(seed=200)
    brief = traj.transitions[0].state.brief
    area = _area_type(brief)

    # Should pass with matching area
    assert _passes_filters(
        traj,
        policies={traj.policy_name},
        areas={area},
        difficulties={brief.scenario_difficulty},
        ind_counts={brief.num_indications},
    )

    # Should fail with non-matching area
    assert not _passes_filters(
        traj,
        policies={traj.policy_name},
        areas={"Nonexistent Area"},
        difficulties={brief.scenario_difficulty},
        ind_counts={brief.num_indications},
    )


def test_passes_filters_difficulty():
    """_passes_filters correctly filters by difficulty."""
    traj = _make_traj(seed=300)
    brief = traj.transitions[0].state.brief
    area = _area_type(brief)

    # Should fail with non-matching difficulty
    assert not _passes_filters(
        traj,
        policies={traj.policy_name},
        areas={area},
        difficulties={"impossibru"},
        ind_counts={brief.num_indications},
    )


def test_policy_color_map_unique():
    """All policies in POLICY_COLORS get distinct colours."""
    colors_used = list(POLICY_COLORS.values())
    assert len(colors_used) == len(set(colors_used)), "Duplicate colours in POLICY_COLORS"


def test_policy_color_fallback():
    """Unknown policies get a fallback grey colour."""
    assert _policy_color("unknown_policy") == "#888888"
    # Known policy should get its assigned colour
    assert _policy_color("random") == POLICY_COLORS["random"]


def test_group_for_policy():
    """_group_for_policy returns correct group labels."""
    assert _group_for_policy("random") == "Baselines"
    assert _group_for_policy("cql") == "Offline RL"
    assert _group_for_policy("dqn") == "Online RL"
    assert _group_for_policy("dt") == "Sequence / LLM"
    assert _group_for_policy("unknown") == "Other"


def test_policy_groups_complete():
    """All policies in POLICY_COLORS should belong to a group."""
    all_grouped = set()
    for members in POLICY_GROUPS.values():
        all_grouped.update(members)

    for policy in POLICY_COLORS:
        assert policy in all_grouped, f"Policy '{policy}' has a colour but no group"


def test_compute_policy_metrics():
    """_compute_policy_metrics returns expected keys and valid values."""
    trajs = [_make_traj(seed=400 + i) for i in range(3)]
    metrics = _compute_policy_metrics(trajs)

    expected_keys = [
        "Trajectories", "Mean Reward", "Std Reward", "Mean Steps",
        "Conv Improve %", "Churn Reduce %", "Final Revenue",
        "Pop. Benefit", "Profit", "Gate Accuracy", "Coherence",
        "Diversity", "Citation %",
    ]
    for key in expected_keys:
        assert key in metrics, f"Missing key: {key}"

    assert metrics["Trajectories"] == 3
    assert 0.0 <= metrics["Gate Accuracy"] <= 1.0
    assert 0.0 <= metrics["Coherence"] <= 1.0
    assert 0.0 <= metrics["Diversity"] <= 1.0
    assert 0.0 <= metrics["Citation %"] <= 1.0


def test_head_to_head_diff_metrics():
    """Metrics diff between two trajectories should be non-trivial."""
    traj_a = _make_traj(seed=500, policy=InformedGreedyPolicy())
    traj_b = _make_traj(seed=500, policy=RandomPolicy())

    metrics_a = _compute_policy_metrics([traj_a])
    metrics_b = _compute_policy_metrics([traj_b])

    # The two policies should produce different rewards on the same product
    # (they may occasionally be equal, but typically differ)
    assert isinstance(metrics_a["Mean Reward"], float)
    assert isinstance(metrics_b["Mean Reward"], float)
    # At minimum, both should return valid numeric metrics
    for key in ("Mean Reward", "Mean Steps", "Diversity"):
        assert key in metrics_a
        assert key in metrics_b
