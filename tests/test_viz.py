"""Test visualization modules: timeline and program tree."""

from __future__ import annotations

from pathlib import Path

from productsim.data.trajectory_generator import generate_trajectory
from productsim.policies.random_policy import RandomPolicy
from productsim.policies.informed_greedy_policy import InformedGreedyPolicy
from productsim.sim.product_generator import generate_product


def test_plot_trajectory_timeline_runs(tmp_path: Path):
    """Timeline plot generates a PNG without error."""
    from productsim.viz.timeline import plot_trajectory_timeline

    hidden, brief = generate_product(seed=90)
    traj = generate_trajectory(hidden, brief, InformedGreedyPolicy(), seed=90)
    out = tmp_path / "timeline.png"
    plot_trajectory_timeline([traj], out)
    assert out.exists()
    assert out.stat().st_size > 0


def test_plot_trajectory_timeline_multi(tmp_path: Path):
    """Timeline handles multiple trajectories side-by-side."""
    from productsim.viz.timeline import plot_trajectory_timeline

    hidden, brief = generate_product(seed=92)
    trajs = [
        generate_trajectory(hidden, brief, InformedGreedyPolicy(), seed=92),
        generate_trajectory(hidden, brief, RandomPolicy(), seed=92),
    ]
    out = tmp_path / "multi_timeline.png"
    plot_trajectory_timeline(trajs, out, labels=["informed_greedy", "random"])
    assert out.exists()
    assert out.stat().st_size > 0


def test_plot_program_tree_matplotlib(tmp_path: Path):
    """Program tree renders using matplotlib fallback."""
    from productsim.viz.tree import plot_program_tree

    hidden, brief = generate_product(seed=91)
    traj = generate_trajectory(hidden, brief, InformedGreedyPolicy(), seed=91)
    out = tmp_path / "tree.png"
    plot_program_tree(traj, out, use_graphviz=False)
    assert out.exists()
    assert out.stat().st_size > 0


def test_plot_empty_trajectory_no_error(tmp_path: Path):
    """Empty trajectory should not crash."""
    from productsim.viz.tree import plot_program_tree
    from productsim.schemas.state import Trajectory

    traj = Trajectory(
        trajectory_id="empty",
        product_id="p1",
        policy_name="test",
        seed=0,
        transitions=[],
        total_reward=0.0,
        final_kpis={},
        terminated_reason="test",
    )
    out = tmp_path / "empty_tree.png"
    plot_program_tree(traj, out, use_graphviz=False)
    # Should not create a file for empty trajectory (just warns)
