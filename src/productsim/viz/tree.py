"""Program tree visualization: compare multiple trajectory paths on a shared graph."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

from productsim.schemas.state import Trajectory
from productsim.sim.action_registry import TEMPLATE_REGISTRY

logger = logging.getLogger("productsim")

_STAGE_COLORS = ["#E8E8E8", "#B3D9FF", "#99E6B3", "#FFD699", "#FF9999"]
_STAGE_NAMES = ["Discovery", "Prototype", "Beta", "Launch", "Optimize"]

# Distinct colors for up to 6 policy paths
_PATH_COLORS = ["#4C72B0", "#C44E52", "#55A868", "#8172B2", "#DD8452", "#DA8BC3"]


def _get_available_templates_by_stage() -> dict[int, list[str]]:
    """Return template_ids available at each stage based on required_stage."""
    by_stage: dict[int, list[str]] = {s: [] for s in range(5)}
    for tid, tmpl in sorted(TEMPLATE_REGISTRY.items()):
        # A template is available at its required_stage and above
        for s in range(tmpl.required_stage, 5):
            by_stage[s].append(tid)
    return by_stage


def plot_program_tree(
    trajectory: Trajectory,
    output_path: str | Path,
    use_graphviz: bool = True,
) -> None:
    """Render a single trajectory's observed path as a clean graph."""
    plot_multi_trajectory_tree([trajectory], output_path, labels=[trajectory.policy_name])


def plot_multi_trajectory_tree(
    trajectories: list[Trajectory],
    output_path: str | Path,
    labels: list[str] | None = None,
) -> None:
    """Render multiple trajectory paths overlaid on a shared stage-based layout.

    Shows visited nodes in color and unvisited (available) nodes greyed out.
    Each trajectory's path is drawn in a distinct color.
    """
    if not trajectories:
        logger.warning("No trajectories to render")
        return

    if labels is None:
        labels = [t.policy_name for t in trajectories]

    # Collect all observed nodes across trajectories
    all_steps: list[list[dict]] = []
    for traj in trajectories:
        steps = []
        for trans in traj.transitions:
            steps.append({
                "template_id": trans.action.current_step.template_id,
                "stage": trans.state.program_tree.current_stage,
                "quarter": trans.state.current_quarter,
                "gate_decision": trans.action.gate_decision.decision if trans.action.gate_decision else None,
                "reward": trans.reward,
            })
        all_steps.append(steps)

    # Determine which stages were visited
    visited_stages: set[int] = set()
    visited_nodes: set[tuple[int, str]] = set()
    for steps in all_steps:
        for step in steps:
            visited_stages.add(step["stage"])
            visited_nodes.add((step["stage"], step["template_id"]))

    # Build layout: only visited templates (no greyed-out unvisited nodes)
    stage_templates: dict[int, list[str]] = {}
    for stage in sorted(visited_stages):
        tids = []
        for step_list in all_steps:
            for step in step_list:
                if step["stage"] == stage and step["template_id"] not in tids:
                    tids.append(step["template_id"])
        stage_templates[stage] = tids

    # Compute layout positions
    max_per_stage = max((len(v) for v in stage_templates.values()), default=1)
    node_positions: dict[tuple[int, str], tuple[float, float]] = {}
    for stage in sorted(stage_templates.keys()):
        tids = stage_templates[stage]
        y = -stage * 2.5
        n = len(tids)
        for i, tid in enumerate(tids):
            x = (i - (n - 1) / 2) * 3.0
            node_positions[(stage, tid)] = (x, y)

    # Figure size
    width = max(12, max_per_stage * 3.2)
    height = max(7, len(stage_templates) * 2.8 + 2)
    fig, ax = plt.subplots(figsize=(width, height))

    # Draw stage background bands
    for stage in sorted(stage_templates.keys()):
        y = -stage * 2.5
        color = _STAGE_COLORS[min(stage, len(_STAGE_COLORS) - 1)]
        band = patches.FancyBboxPatch(
            (-width / 2 + 0.5, y - 0.8), width - 1, 1.6,
            boxstyle="round,pad=0.2", facecolor=color, alpha=0.15,
            edgecolor="none",
        )
        ax.add_patch(band)
        ax.text(
            -width / 2 + 1.0, y + 0.55, f"Stage {stage}: {_STAGE_NAMES[min(stage, 4)]}",
            fontsize=7, color="#555555", style="italic",
        )

    # Draw visited nodes only
    for stage in sorted(stage_templates.keys()):
        for tid in stage_templates[stage]:
            key = (stage, tid)
            x, y = node_positions[key]

            facecolor = _STAGE_COLORS[min(stage, len(_STAGE_COLORS) - 1)]
            rect = patches.FancyBboxPatch(
                (x - 1.2, y - 0.35), 2.4, 0.7,
                boxstyle="round,pad=0.15",
                facecolor=facecolor, edgecolor="#333333", linewidth=1.2,
            )
            ax.add_patch(rect)

            short_name = tid.replace("_", " ")
            if len(short_name) > 18:
                short_name = short_name[:16] + ".."
            ax.text(x, y, short_name, ha="center", va="center", fontsize=6.5,
                    fontweight="bold", color="black")

    # Draw trajectory paths as colored edges
    for traj_idx, steps in enumerate(all_steps):
        color = _PATH_COLORS[traj_idx % len(_PATH_COLORS)]
        offset = (traj_idx - len(all_steps) / 2 + 0.5) * 0.15  # Slight horizontal offset per trajectory

        # Draw START marker
        if steps:
            first_key = (steps[0]["stage"], steps[0]["template_id"])
            fx, fy = node_positions[first_key]
            ax.plot(fx + offset, fy + 0.6, "v", color=color, markersize=10, zorder=5)

        for i in range(len(steps) - 1):
            from_key = (steps[i]["stage"], steps[i]["template_id"])
            to_key = (steps[i + 1]["stage"], steps[i + 1]["template_id"])

            x1, y1 = node_positions[from_key]
            x2, y2 = node_positions[to_key]

            # Draw arrow with offset
            ax.annotate(
                "", xy=(x2 + offset, y2 + 0.35), xytext=(x1 + offset, y1 - 0.35),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=color,
                    lw=2.0,
                    alpha=0.8,
                    connectionstyle="arc3,rad=0.05",
                ),
                zorder=4,
            )

            # Gate decision annotation
            gd = steps[i]["gate_decision"]
            if gd and steps[i]["stage"] != steps[i + 1]["stage"]:
                mid_x = (x1 + x2) / 2 + offset
                mid_y = (y1 + y2) / 2
                gd_color = {"go": "#2ca02c", "no_go": "#d62728", "pivot": "#ff7f0e"}.get(gd, "#888")
                ax.text(mid_x + 0.3, mid_y, gd, fontsize=5.5, color=gd_color, fontweight="bold")

    # Legend for trajectories
    legend_handles = []
    for i, label in enumerate(labels[:len(all_steps)]):
        color = _PATH_COLORS[i % len(_PATH_COLORS)]
        legend_handles.append(
            plt.Line2D([], [], color=color, linewidth=2.5, label=label)
        )
    # Stage legend
    for s_idx in sorted(stage_templates.keys()):
        legend_handles.append(
            patches.Patch(color=_STAGE_COLORS[min(s_idx, 4)], alpha=0.5, label=_STAGE_NAMES[min(s_idx, 4)])
        )

    ax.legend(handles=legend_handles, fontsize=7, loc="upper right", framealpha=0.9)

    # Product info in title
    product_ids = list(set(t.product_id[:8] for t in trajectories))
    title = f"Trajectory Comparison: {', '.join(labels[:len(all_steps)])}"
    if len(product_ids) == 1:
        subtitle_parts = [f"Product: {product_ids[0]}"]
        # Add area and difficulty if available
        first_traj = trajectories[0]
        if first_traj.transitions:
            brief = first_traj.transitions[0].state.brief
            if brief.area_name:
                subtitle_parts.append(brief.area_name)
            subtitle_parts.append(f"Difficulty: {brief.scenario_difficulty}")
        title += f"\n{' | '.join(subtitle_parts)}"

    ax.set_title(title, fontsize=12, fontweight="bold", pad=15)
    ax.set_aspect("equal")
    ax.autoscale()
    ax.axis("off")

    # Tight margins
    ax.margins(0.1)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    logger.info(f"Program tree saved to {output_path}")
