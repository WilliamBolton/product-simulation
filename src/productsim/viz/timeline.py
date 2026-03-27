"""Timeline visualization: KPI evolution, stage bands, and action annotations."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import numpy as np

from productsim.schemas.state import Trajectory
from productsim.sim.action_registry import TEMPLATE_REGISTRY, ActionCategory

logger = logging.getLogger("productsim")

# Stage names and colors
_STAGE_NAMES = ["Discovery", "Prototype", "Beta", "Launch", "Optimize"]
_STAGE_COLORS = ["#E8E8E8", "#B3D9FF", "#99E6B3", "#FFD699", "#FF9999"]

# Category colors for action annotations
_CATEGORY_COLORS = {
    ActionCategory.RESEARCH: "#4C72B0",
    ActionCategory.TESTING: "#55A868",
    ActionCategory.ROLLOUT: "#C44E52",
    ActionCategory.PRICING: "#8172B2",
    ActionCategory.RETENTION: "#CCB974",
    ActionCategory.INFRASTRUCTURE: "#64B5CD",
    ActionCategory.EXPANSION: "#DD8452",
    ActionCategory.ANALYSIS: "#937860",
    ActionCategory.COMPETITIVE: "#DA8BC3",
    ActionCategory.COMPLIANCE: "#8C8C8C",
    ActionCategory.SKIP: "#CCCCCC",
}


def _extract_timeline_data(traj: Trajectory) -> dict:
    """Extract plottable time series from a trajectory."""
    quarters: list[float] = []
    conversion = []
    churn = []
    revenue = []
    stages = []
    actions = []
    gate_decisions = []

    for trans in traj.transitions:
        q = trans.state.current_quarter
        kpis = trans.state.current_kpis
        quarters.append(q)
        conversion.append(kpis["conversion_rate"])
        churn.append(kpis["churn_rate"])
        revenue.append(kpis["revenue"])
        stages.append(trans.state.program_tree.current_stage)
        actions.append(trans.action.current_step.template_id)

        if trans.action.gate_decision is not None:
            gate_decisions.append({
                "quarter": q,
                "decision": trans.action.gate_decision.decision,
                "stage": trans.state.program_tree.current_stage,
            })

    # Add final state KPIs
    if traj.transitions:
        final_kpis = traj.final_kpis
        quarters.append(traj.transitions[-1].next_state.current_quarter)
        conversion.append(final_kpis.get("conversion_rate", conversion[-1]))
        churn.append(final_kpis.get("churn_rate", churn[-1]))
        revenue.append(final_kpis.get("revenue", revenue[-1]))
        stages.append(traj.transitions[-1].next_state.program_tree.current_stage)

    # Build quarter positions for the step midpoints (for action annotations)
    action_quarters = []
    for trans in traj.transitions:
        mid = (trans.state.current_quarter + trans.next_state.current_quarter) / 2.0
        action_quarters.append(mid)

    return {
        "quarters": quarters,
        "conversion": conversion,
        "churn": churn,
        "revenue": revenue,
        "stages": stages,
        "actions": actions,
        "action_quarters": action_quarters,
        "gate_decisions": gate_decisions,
        "quarter_limit": traj.transitions[0].state.brief.quarter_limit if traj.transitions else 12,
        "total_reward": traj.total_reward,
    }


def plot_trajectory_timeline(
    trajectories: list[Trajectory],
    output_path: str | Path,
    labels: list[str] | None = None,
) -> None:
    """Generate a multi-panel timeline comparing trajectories side-by-side.

    Each trajectory gets a column with three panels:
    - KPI evolution lines (conversion rate, churn rate, revenue)
    - Stage progression with gate decision markers
    - Action sequence as colored bars
    """
    n = min(len(trajectories), 4)
    if labels is None:
        labels = [t.policy_name for t in trajectories[:n]]

    fig = plt.figure(figsize=(6 * n, 11))
    outer_gs = gridspec.GridSpec(1, n, figure=fig, wspace=0.35)

    for col_idx in range(n):
        traj = trajectories[col_idx]
        data = _extract_timeline_data(traj)
        qs = data["quarters"]
        qlim = data["quarter_limit"]

        inner_gs = outer_gs[col_idx].subgridspec(3, 1, height_ratios=[3, 1.2, 2], hspace=0.2)

        # --- Panel 1: KPI lines ---
        ax_kpi = fig.add_subplot(inner_gs[0])

        ax_kpi.plot(qs, data["conversion"], "o-", label="Conversion Rate", color="#4C72B0", markersize=4, linewidth=1.8)
        ax_kpi.plot(qs, data["churn"], "s-", label="Churn Rate", color="#C44E52", markersize=4, linewidth=1.8)

        # Revenue on secondary axis
        ax_rev = ax_kpi.twinx()
        ax_rev.plot(qs, data["revenue"], "^-", label="Revenue", color="#55A868", markersize=4, linewidth=1.8, alpha=0.8)
        ax_rev.set_ylabel("Revenue", fontsize=8, color="#55A868")
        ax_rev.tick_params(axis="y", labelsize=7, colors="#55A868")

        ax_kpi.set_ylabel("Rate", fontsize=9)
        ax_kpi.set_title(f"{labels[col_idx]}\nReward: {data['total_reward']:.2f}", fontsize=11, fontweight="bold")
        ax_kpi.tick_params(axis="both", labelsize=7)
        ax_kpi.set_xticklabels([])
        ax_kpi.set_xlim(-0.5, qlim + 0.5)

        # Combined legend
        lines_kpi, labels_kpi = ax_kpi.get_legend_handles_labels()
        lines_rev, labels_rev = ax_rev.get_legend_handles_labels()
        ax_kpi.legend(lines_kpi + lines_rev, labels_kpi + labels_rev, fontsize=7, loc="upper left")

        # --- Panel 2: Stage progression ---
        ax_stage = fig.add_subplot(inner_gs[1])

        # Draw stage bands — group consecutive identical stages
        i = 0
        while i < len(data["stages"]):
            stage = data["stages"][i]
            q_start = qs[i]
            # Find how long this stage lasts
            j = i + 1
            while j < len(data["stages"]) and data["stages"][j] == stage:
                j += 1
            q_end = qs[j - 1] + (qs[min(j, len(qs) - 1)] - qs[j - 1]) if j < len(qs) else qlim
            if j < len(qs):
                q_end = qs[j]
            else:
                q_end = qlim

            color = _STAGE_COLORS[min(stage, len(_STAGE_COLORS) - 1)]
            ax_stage.barh(
                0, q_end - q_start, left=q_start, height=0.6,
                color=color, edgecolor="white", linewidth=0.5,
            )
            # Label the stage inside the band
            mid_q = (q_start + q_end) / 2
            ax_stage.text(
                mid_q, 0, f"S{stage}", fontsize=7, ha="center", va="center",
                fontweight="bold", color="#333333",
            )
            i = j

        # Gate decision markers
        for gd in data["gate_decisions"]:
            marker = {"go": "^", "no_go": "x", "pivot": "D"}.get(gd["decision"], "o")
            color = {"go": "#2ca02c", "no_go": "#d62728", "pivot": "#ff7f0e"}.get(gd["decision"], "gray")
            ax_stage.plot(gd["quarter"], 0.4, marker=marker, color=color, markersize=8, zorder=5)
            ax_stage.annotate(
                gd["decision"], (gd["quarter"], 0.4), textcoords="offset points",
                xytext=(0, 8), fontsize=5, ha="center", color=color, fontweight="bold",
            )

        ax_stage.set_xlim(-0.5, qlim + 0.5)
        ax_stage.set_yticks([])
        ax_stage.set_ylim(-0.5, 0.8)
        ax_stage.set_ylabel("Stage", fontsize=9)
        ax_stage.tick_params(axis="x", labelsize=7)
        ax_stage.set_xticklabels([])

        # Stage legend (first column only)
        if col_idx == 0:
            patches = [mpatches.Patch(color=_STAGE_COLORS[i], label=_STAGE_NAMES[i]) for i in range(5)]
            gate_markers = [
                plt.Line2D([], [], marker="^", color="#2ca02c", linestyle="", markersize=6, label="Go"),
                plt.Line2D([], [], marker="x", color="#d62728", linestyle="", markersize=6, label="No-Go"),
                plt.Line2D([], [], marker="D", color="#ff7f0e", linestyle="", markersize=6, label="Pivot"),
            ]
            ax_stage.legend(handles=patches + gate_markers, fontsize=5, loc="lower left", ncol=4, framealpha=0.8)

        # --- Panel 3: Action annotations ---
        ax_act = fig.add_subplot(inner_gs[2])
        for i, (aq, action_tid) in enumerate(zip(data["action_quarters"], data["actions"])):
            tmpl = TEMPLATE_REGISTRY.get(action_tid)
            cat = tmpl.category if tmpl else ActionCategory.SKIP
            color = _CATEGORY_COLORS.get(cat, "#CCCCCC")
            duration = tmpl.duration_quarters if tmpl else 1
            ax_act.barh(
                i, duration, left=aq - duration / 2,
                height=0.7, color=color, alpha=0.85, edgecolor="white", linewidth=0.5,
            )
            # Readable short name
            short = action_tid.replace("_", " ")
            if len(short) > 16:
                short = short[:14] + ".."
            ax_act.text(aq, i, short, fontsize=5.5, ha="center", va="center", color="black")

        ax_act.set_xlim(-0.5, qlim + 0.5)
        ax_act.set_xlabel("Quarter", fontsize=9)
        ax_act.set_ylabel("Step", fontsize=9)
        ax_act.tick_params(axis="both", labelsize=7)
        ax_act.invert_yaxis()

    # Add KPI definitions as figure footnote
    fig.text(
        0.5, 0.01,
        "Conversion Rate = fraction of users becoming paying customers  |  "
        "Churn Rate = fraction of customers lost per period  |  "
        "Revenue = cumulative revenue from product actions minus costs",
        ha="center", fontsize=7, style="italic", color="#666666",
    )

    plt.suptitle("Trajectory Timeline Comparison", fontsize=14, fontweight="bold", y=0.99)
    fig.subplots_adjust(bottom=0.05, top=0.94)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Timeline plot saved to {output_path}")
