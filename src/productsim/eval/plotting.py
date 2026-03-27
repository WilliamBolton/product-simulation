"""Matplotlib plots for evaluation results (percentage-based metrics).

Designed to scale gracefully with 10+ policies using horizontal bar charts,
consistent policy colours, and grouped panels.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from productsim.schemas.training import EvalMetrics

logger = logging.getLogger("productsim")

# ---------------------------------------------------------------------------
# Policy colour mapping (consistent with dashboard)
# ---------------------------------------------------------------------------

POLICY_COLORS: dict[str, str] = {
    "random": "#8c8c8c",
    "heuristic": "#636efa",
    "informed_greedy": "#00cc96",
    "optimal": "#ffa15a",
    "bc": "#ef553b",
    "bc_all": "#e377c2",
    "cql": "#ab63fa",
    "iql": "#19d3f3",
    "awac": "#ff6692",
    "pref": "#b6e880",
    "irl": "#fecb52",
    "irl_awac": "#d4a017",
    "irl_cql": "#e6ab02",
    "irl_iql": "#a6761d",
    "dqn": "#1f77b4",
    "ppo": "#ff7f0e",
    "irl_dqn": "#4a90d9",
    "irl_ppo": "#e6550d",
    "dt": "#2ca02c",
    "sft": "#d62728",
    "sft_all": "#c5b0d5",
    "llm": "#9467bd",
}

_GROUP_ORDER = {
    "random": 0, "heuristic": 1, "informed_greedy": 2, "optimal": 3,
    "bc": 10, "bc_all": 10.5, "cql": 11, "iql": 12, "awac": 13, "pref": 14, "irl": 15,
    "irl_awac": 16, "irl_cql": 17, "irl_iql": 18,
    "dqn": 20, "ppo": 21, "irl_dqn": 22, "irl_ppo": 23,
    "dt": 30, "sft": 31, "sft_all": 32, "llm": 33,
}


def _policy_color(name: str) -> str:
    """Get colour for a policy name (fallback to grey)."""
    # Try exact match first, then try stripping prefixes
    if name in POLICY_COLORS:
        return POLICY_COLORS[name]
    clean = name.replace("learned_", "").lower()
    return POLICY_COLORS.get(clean, "#888888")


def _display_name(name: str) -> str:
    """Shorten policy name for display."""
    dn = name.replace("learned_", "")
    if dn.upper() in ("RANDOM", "HEURISTIC", "INFORMED_GREEDY", "OPTIMAL"):
        return dn.replace("_", " ").title()
    return dn.upper()


def _sort_key(name: str) -> float:
    """Sort policies by group order."""
    clean = name.replace("learned_", "").lower()
    return _GROUP_ORDER.get(clean, 99)


def plot_eval_comparison(
    results: dict[str, EvalMetrics],
    output_path: str | Path,
    training_histories: dict[str, list[float]] | None = None,
) -> None:
    """Generate evaluation comparison plots.

    Uses horizontal bar charts for readability with many policies,
    consistent policy colours, and grouped metric panels.
    """
    import matplotlib.pyplot as plt

    # Sort policies by group
    names = sorted(results.keys(), key=_sort_key)

    # Determine number of panels
    has_pop_data = any(
        getattr(results[n], "mean_pop_benefit", 0) > 0 for n in results
    )
    n_panels = 2
    if has_pop_data:
        n_panels += 1
    if training_histories:
        n_panels += 1

    n_policies = len(names)
    bar_height = max(3, n_policies * 0.4)

    fig, axes = plt.subplots(
        n_panels, 1, figsize=(12, bar_height * n_panels + 2),
        gridspec_kw={"hspace": 0.5},
    )
    axes = list(axes) if n_panels > 1 else [axes]

    display_names = [_display_name(n) for n in names]
    colors = [_policy_color(n) for n in names]
    y = np.arange(n_policies)

    # --- Panel 1: Reward & KPI improvements (grouped horizontal bars) ---
    ax = axes[0]

    metric_groups = [
        ("mean_reward", "Mean Reward", "#4C72B0"),
        ("pct_conversion_improvement", "Conv Improve %", "#55A868"),
        ("pct_churn_reduction", "Churn Reduce %", "#C44E52"),
        ("mean_final_revenue", "Final Revenue", "#8172B2"),
    ]

    bar_w = 0.18
    for i, (key, label, color) in enumerate(metric_groups):
        values = [getattr(results[n], key, 0.0) for n in names]
        offset = (i - len(metric_groups) / 2 + 0.5) * bar_w
        bars = ax.barh(
            y + offset, values, bar_w,
            label=label, color=color, edgecolor="white", linewidth=0.5,
        )
        for bar, val in zip(bars, values):
            if abs(val) > 0.01:
                ax.text(
                    bar.get_width() + 0.01 * max(abs(v) for v in values if v != 0),
                    bar.get_y() + bar.get_height() / 2,
                    f"{val:.2f}", va="center", fontsize=6, color=color,
                )

    ax.set_yticks(y)
    ax.set_yticklabels(display_names, fontsize=9)
    ax.set_xlabel("Value", fontsize=9)
    ax.set_title("Reward & KPI Improvements", fontsize=11, fontweight="bold")
    ax.legend(fontsize=7, loc="best")
    ax.axvline(x=0, color="black", linewidth=0.5, linestyle="--", alpha=0.5)
    ax.grid(axis="x", alpha=0.3)

    # --- Panel 2: Policy quality metrics ---
    ax2 = axes[1]

    quality_metrics = [
        ("gate_accuracy", "Gate Accuracy", "#2ca02c"),
        ("strategy_coherence", "Strategy Coherence", "#d62728"),
        ("action_diversity", "Action Diversity", "#9467bd"),
        ("verification_pass_rate", "Citation Rate", "#8c564b"),
    ]

    bar_w2 = 0.18
    for i, (key, label, color) in enumerate(quality_metrics):
        values = [getattr(results[n], key, 0.0) for n in names]
        offset = (i - len(quality_metrics) / 2 + 0.5) * bar_w2
        bars = ax2.barh(
            y + offset, values, bar_w2,
            label=label, color=color, edgecolor="white", linewidth=0.5,
        )
        for bar, val in zip(bars, values):
            if val > 0.01:
                ax2.text(
                    bar.get_width() + 0.01,
                    bar.get_y() + bar.get_height() / 2,
                    f"{val:.2f}", va="center", fontsize=6, color=color,
                )

    ax2.set_yticks(y)
    ax2.set_yticklabels(display_names, fontsize=9)
    ax2.set_xlabel("Score (0-1)", fontsize=9)
    ax2.set_title("Policy Quality Metrics", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=7, loc="best")
    ax2.set_xlim(0, 1.15)
    ax2.grid(axis="x", alpha=0.3)

    ax2.text(
        0.98, 0.02,
        "Gate Accuracy: correct go/no-go decisions vs KPI conditions\n"
        "Coherence: fraction of steps following declared future plan\n"
        "Diversity: fraction of 12 action types used\n"
        "Citation Rate: fraction of steps with evidence citations",
        transform=ax2.transAxes, fontsize=5.5, verticalalignment="bottom",
        horizontalalignment="right",
        style="italic", color="#666666",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )

    panel_idx = 2

    # --- Panel 3 (optional): Programme Outcomes ---
    if has_pop_data:
        ax_pop = axes[panel_idx]
        panel_idx += 1

        outcome_metrics = [
            ("mean_pop_benefit", "Pop. Benefit", "#1f77b4"),
            ("mean_profit", "Profit", "#ff7f0e"),
        ]

        bar_w3 = 0.3
        for i, (key, label, color) in enumerate(outcome_metrics):
            values = [getattr(results[n], key, 0.0) for n in names]
            offset = (i - len(outcome_metrics) / 2 + 0.5) * bar_w3
            bars = ax_pop.barh(
                y + offset, values, bar_w3,
                label=label, color=color, edgecolor="white", linewidth=0.5,
            )
            for bar, val in zip(bars, values):
                if abs(val) > 0.01:
                    fmt = f"{val:,.0f}" if key == "mean_pop_benefit" else f"{val:.2f}"
                    ax_pop.text(
                        bar.get_width() + 0.01 * max(abs(v) for v in values if v != 0),
                        bar.get_y() + bar.get_height() / 2,
                        fmt, va="center", fontsize=6, color=color,
                    )

        ax_pop.set_yticks(y)
        ax_pop.set_yticklabels(display_names, fontsize=9)
        ax_pop.set_xlabel("Value", fontsize=9)
        ax_pop.set_title("Programme Outcomes", fontsize=11, fontweight="bold")
        ax_pop.legend(fontsize=7, loc="best")
        ax_pop.grid(axis="x", alpha=0.3)

        ax_pop.text(
            0.98, 0.02,
            "Pop. Benefit: market_size x conversion x stage_reach\n"
            "Profit: revenue x population / 1M (NPV proxy)",
            transform=ax_pop.transAxes, fontsize=5.5, verticalalignment="bottom",
            horizontalalignment="right",
            style="italic", color="#666666",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )

    # --- Final panel (optional): Learning curves ---
    if training_histories and panel_idx < len(axes):
        ax3 = axes[panel_idx]

        # Extended colour and label maps for all methods
        hist_colors = {
            "bc": "#ef553b", "bc_greedy": "#17becf", "bc_optimal": "#1a9850", "bc_mix": "#91bfdb", "bc_all": "#e377c2",
            "pref": "#b6e880", "cql": "#ab63fa", "iql": "#19d3f3",
            "awac": "#ff6692", "dqn": "#1f77b4", "ppo": "#ff7f0e", "dt": "#2ca02c",
            "irl": "#fecb52", "irl_awac": "#d4a017",
            "irl_cql": "#e6ab02", "irl_iql": "#a6761d",
            "irl_dqn": "#4a90d9", "irl_ppo": "#e6550d",
        }
        hist_labels = {
            "bc": "BC (Heuristic)", "bc_greedy": "BC (Informed Greedy)",
            "bc_optimal": "BC (Optimal)", "bc_mix": "BC (Mixed)", "bc_all": "BC (All Policies)",
            "pref": "Preference Model", "cql": "CQL", "iql": "IQL",
            "awac": "AWAC", "dqn": "DQN", "ppo": "PPO", "dt": "Decision Transformer",
            "irl": "IRL Reward", "irl_awac": "IRL AWAC",
            "irl_cql": "IRL Policy (CQL)", "irl_iql": "IRL Policy (IQL)",
            "irl_dqn": "IRL DQN", "irl_ppo": "IRL PPO",
        }

        for name, hist in training_histories.items():
            color = hist_colors.get(name, "#888888")
            label = hist_labels.get(name, name)
            ax3.plot(hist, label=label, color=color, linewidth=1.5)
            ax3.annotate(
                f"{hist[-1]:.2f}", (len(hist) - 1, hist[-1]),
                textcoords="offset points", xytext=(5, 0),
                fontsize=7, color=color,
            )

        ax3.set_xlabel("Epoch", fontsize=9)
        ax3.set_ylabel("Loss", fontsize=9)
        ax3.set_title("Training Loss Curves", fontsize=11, fontweight="bold")
        ax3.legend(fontsize=7, ncol=2)
        ax3.grid(alpha=0.3)

        ax3.text(
            0.02, 0.98,
            "BC/Pref: supervised learning (stable)\n"
            "CQL/IQL/AWAC: offline RL (noisier)\n"
            "DQN/PPO: online RL | IRL: reward learning",
            transform=ax3.transAxes, fontsize=6, verticalalignment="top",
            style="italic", color="#666666",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )

    plt.suptitle("Policy Evaluation Comparison", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Plot saved to {output_path}")
