"""Streamlit interactive dashboard for exploring trajectories.

Launch via CLI: `sim dashboard`
Or directly: `streamlit run src/productsim/viz/dashboard.py -- --trajectories data/trajectories`
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

try:
    import streamlit as st
except ImportError:
    raise ImportError(
        "Streamlit is required for the dashboard. "
        "Install it with: uv pip install 'productsim[dashboard]'"
    )

import numpy as np

from productsim.schemas.product import CATEGORY_TO_AREA
from productsim.schemas.state import Trajectory


# ---------------------------------------------------------------------------
# Constants: policy groups & colours
# ---------------------------------------------------------------------------

POLICY_GROUPS: dict[str, list[str]] = {
    "Baselines": ["random", "heuristic", "informed_greedy", "optimal"],
    "Offline RL": ["bc", "bc_all", "cql", "iql", "awac", "pref", "irl", "irl_awac", "irl_cql", "irl_iql"],
    "Online RL": ["dqn", "ppo", "irl_dqn", "irl_ppo"],
    "Sequence / LLM": ["dt", "sft", "sft_all", "llm"],
}

POLICY_COLORS: dict[str, str] = {
    # Baselines
    "random": "#8c8c8c",
    "heuristic": "#636efa",
    "informed_greedy": "#00cc96",
    "optimal": "#ffa15a",
    # Offline RL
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
    # Online RL
    "dqn": "#1f77b4",
    "ppo": "#ff7f0e",
    "irl_dqn": "#4a90d9",
    "irl_ppo": "#e6550d",
    # Sequence / LLM
    "dt": "#2ca02c",
    "sft": "#d62728",
    "sft_all": "#c5b0d5",
    "llm": "#9467bd",
}


def _policy_color(name: str) -> str:
    """Get a consistent colour for a policy name."""
    return POLICY_COLORS.get(name, "#888888")


def _group_for_policy(name: str) -> str:
    """Return the group label for a policy name."""
    for group, members in POLICY_GROUPS.items():
        if name in members:
            return group
    return "Other"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_trajectories(path: Path, filename: str = "trajectories.jsonl") -> list[Trajectory]:
    """Load trajectories from a JSONL file."""
    traj_path = path / filename if path.is_dir() else path
    if not traj_path.exists():
        return []
    lines = traj_path.read_text().strip().split("\n")
    return [Trajectory.model_validate_json(line) for line in lines if line.strip()]


def _kpi_series(traj: Trajectory) -> dict[str, list[float]]:
    """Extract per-step KPI time series."""
    series: dict[str, list[float]] = {
        "quarter": [],
        "conversion_rate": [],
        "churn_rate": [],
        "revenue": [],
        "pop_benefit": [],
    }
    for trans in traj.transitions:
        series["quarter"].append(trans.state.current_quarter)
        for k in ("conversion_rate", "churn_rate", "revenue", "pop_benefit"):
            series[k].append(trans.state.current_kpis.get(k, 0.0))
    # Final state
    if traj.transitions:
        last = traj.transitions[-1]
        series["quarter"].append(last.next_state.current_quarter)
        for k in ("conversion_rate", "churn_rate", "revenue", "pop_benefit"):
            series[k].append(traj.final_kpis.get(k, 0.0))
    return series


def _area_type(brief) -> str:
    """Derive area type from brief category (e.g. 'regulated_fintech')."""
    return CATEGORY_TO_AREA.get(brief.category, "unknown") if brief else "unknown"


def _area_type_display(area: str) -> str:
    """Human-readable area type label."""
    return area.replace("_", " ").title()


def _passes_filters(
    traj: Trajectory,
    policies: set[str],
    areas: set[str],
    difficulties: set[str],
    ind_counts: set[int],
) -> bool:
    """Return True if trajectory passes all active sidebar filters."""
    if traj.policy_name not in policies:
        return False
    brief = traj.transitions[0].state.brief if traj.transitions else None
    if brief:
        area = _area_type(brief)
        if area not in areas:
            return False
        if brief.scenario_difficulty not in difficulties:
            return False
        if brief.num_indications not in ind_counts:
            return False
    return True


def _compute_policy_metrics(
    trajs: list[Trajectory],
) -> dict[str, float]:
    """Compute aggregate metrics for a group of trajectories (single policy)."""
    if not trajs:
        return {}
    rewards = [t.total_reward for t in trajs]
    steps = [len(t.transitions) for t in trajs]

    conv_imps = []
    churn_reds = []
    final_revenues = []
    for t in trajs:
        if t.transitions:
            start = t.transitions[0].state.current_kpis
            final = t.final_kpis
            s_cv = start.get("conversion_rate", 0.01)
            conv_imps.append((final.get("conversion_rate", 0) - s_cv) / max(abs(s_cv), 0.001))
            s_ch = start.get("churn_rate", 0.01)
            churn_reds.append((s_ch - final.get("churn_rate", 0)) / max(abs(s_ch), 0.001))
            final_revenues.append(final.get("revenue", 0.0))

    pop_vals = [t.final_kpis.get("pop_benefit", 0) for t in trajs]
    profit_vals = [
        t.final_kpis.get("revenue", 0) * t.final_kpis.get("pop_benefit", 0) / 1e6
        for t in trajs
    ]

    # Gate accuracy, coherence, diversity
    gate_correct = 0
    gate_total = 0
    coherent_steps = 0
    total_coherence_steps = 0
    all_templates_used: set[str] = set()
    citation_steps = 0
    total_steps = 0
    for t in trajs:
        prev_plan_ids: list[str] = []
        for trans in t.transitions:
            total_steps += 1
            tid = trans.action.current_step.template_id
            all_templates_used.add(tid)
            if trans.action.citations:
                citation_steps += 1
            if trans.action.gate_decision is not None:
                gate_total += 1
                decision = trans.action.gate_decision.decision
                kpis = trans.next_state.current_kpis
                conditions_met = kpis.get("conversion_rate", 0) > 0.15 and kpis.get("churn_rate", 1) < 0.3
                if (decision == "go" and conditions_met) or (decision == "no_go" and not conditions_met):
                    gate_correct += 1
                elif decision == "pivot":
                    gate_correct += 0.5
            if prev_plan_ids:
                total_coherence_steps += 1
                if tid in prev_plan_ids:
                    coherent_steps += 1
            prev_plan_ids = [ps.template_id for ps in trans.action.future_plan]

    return {
        "Trajectories": len(trajs),
        "Mean Reward": float(np.mean(rewards)),
        "Std Reward": float(np.std(rewards)),
        "Mean Steps": float(np.mean(steps)),
        "Conv Improve %": float(np.mean(conv_imps) * 100) if conv_imps else 0.0,
        "Churn Reduce %": float(np.mean(churn_reds) * 100) if churn_reds else 0.0,
        "Final Revenue": float(np.mean(final_revenues)) if final_revenues else 0.0,
        "Pop. Benefit": float(np.mean(pop_vals)),
        "Profit": float(np.mean(profit_vals)),
        "Gate Accuracy": gate_correct / max(gate_total, 1),
        "Coherence": coherent_steps / max(total_coherence_steps, 1),
        "Diversity": len(all_templates_used) / 12.0,
        "Citation %": citation_steps / max(total_steps, 1),
    }


def _generate_llm_summary(traj: Trajectory) -> str:
    """Generate a plain-text summary of a trajectory using OpenAI."""
    try:
        from openai import OpenAI
    except ImportError:
        return "_OpenAI not installed. Run `uv pip install 'productsim[llm]'` for LLM summaries._"

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return "_Set OPENAI_API_KEY in your .env file for LLM summaries._"

    steps_text = []
    for i, trans in enumerate(traj.transitions):
        kpis = trans.state.current_kpis
        step_info = (
            f"Step {i}: Q{trans.state.current_quarter}, Stage {trans.state.program_tree.current_stage}, "
            f"Action: {trans.action.current_step.template_id}, "
            f"Conv: {kpis.get('conversion_rate', 0):.4f}, Churn: {kpis.get('churn_rate', 0):.4f}, "
            f"Rev: {kpis.get('revenue', 0):.4f}, Reward: {trans.reward:.3f}"
        )
        if trans.action.gate_decision:
            step_info += f", Gate: {trans.action.gate_decision.decision}"
        steps_text.append(step_info)

    final_kpis = traj.final_kpis
    prompt = f"""Summarize this product experiment trajectory concisely (3-5 sentences).
Focus on: what strategy was used, key turning points, whether it was successful, and what could improve.

Policy: {traj.policy_name}
Product: {traj.product_id[:12]}
Total Reward: {traj.total_reward:.3f}
Final KPIs: Conv={final_kpis.get('conversion_rate', 0):.4f}, Churn={final_kpis.get('churn_rate', 0):.4f}, Rev={final_kpis.get('revenue', 0):.4f}
Terminated: {traj.terminated_reason}

Steps:
{chr(10).join(steps_text)}"""

    try:
        client = OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_completion_tokens=300,
            temperature=0.3,
        )
        return response.choices[0].message.content or "No summary generated."
    except Exception as e:
        return f"_Error generating summary: {e}_"


_STAGE_NAMES = ["Discovery", "Prototype", "Beta", "Launch", "Optimize"]
_STAGE_COLORS = ["#E8E8E8", "#B3D9FF", "#99E6B3", "#FFD699", "#FF9999"]
_PATH_COLORS = ["#4C72B0", "#C44E52", "#55A868", "#8172B2", "#DD8452", "#DA8BC3"]


_INDICATION_BORDER_COLORS = ["#2E86AB", "#A23B72", "#F18F01", "#1B998B", "#C73E1D", "#3B1F2B"]


def _build_graphviz_dot(
    trajectories: list[Trajectory],
    labels: list[str],
    *,
    show_full_graph: bool = False,
    show_rewards: bool = False,
) -> str:
    """Build a Graphviz DOT string for interactive program tree rendering.

    Shows visited nodes grouped by indication and stage, with policy paths
    as coloured edges. Indication switches are shown as dashed edges.

    Args:
        show_full_graph: When True, add faded ghost nodes for all templates
            available at each visited stage (the "road not taken").
        show_rewards: When True, annotate edges with the step reward.
    """
    from productsim.sim.action_registry import TEMPLATE_REGISTRY

    dot_lines = [
        "digraph ProgramTree {",
        '  rankdir=TB;',
        '  bgcolor="white";',
        '  node [shape=box, style="rounded,filled", fontsize=10, fontname="Helvetica"];',
        '  edge [fontsize=8, fontname="Helvetica"];',
        '  compound=true;',
        "",
    ]

    # Collect visited nodes per trajectory, tracking indication
    all_steps: list[list[dict]] = []
    for traj in trajectories:
        steps = []
        for trans in traj.transitions:
            indication = getattr(trans.state, "current_indication", "") or ""
            pivot_ind = None
            gd = trans.action.gate_decision
            if gd and gd.decision == "pivot":
                pivot_ind = getattr(gd, "pivot_target_indication", None)
            steps.append({
                "template_id": trans.action.current_step.template_id,
                "stage": trans.state.program_tree.current_stage,
                "quarter": trans.state.current_quarter,
                "gate_decision": gd.decision if gd else None,
                "pivot_target_indication": pivot_ind,
                "indication": indication,
                "reward": trans.reward,
            })
        all_steps.append(steps)

    # Collect unique visited nodes keyed by (indication, stage, tid)
    visited_nodes: dict[tuple[str, int, str], str] = {}
    for steps in all_steps:
        for step in steps:
            key = (step["indication"], step["stage"], step["template_id"])
            if key not in visited_nodes:
                safe_ind = step["indication"].replace(" ", "_").replace("-", "_")[:20]
                safe_tid = step["template_id"].replace(" ", "_")
                node_id = f"i{safe_ind}_s{step['stage']}_{safe_tid}"
                visited_nodes[key] = node_id

    # Collect visited (indication, stage) pairs and stages for ghost nodes
    visited_keys = set(visited_nodes.keys())
    visited_ind_stages: set[tuple[str, int]] = set()
    for k in visited_keys:
        visited_ind_stages.add((k[0], k[1]))
    visited_stages_only = sorted(set(k[1] for k in visited_keys))

    # Ghost nodes: all templates eligible at each visited stage, minus visited ones
    ghost_nodes: dict[tuple[str, int, str], str] = {}
    if show_full_graph:
        for stage in range(max(visited_stages_only) + 1 if visited_stages_only else 0):
            eligible_tids = [
                tid for tid, tmpl in TEMPLATE_REGISTRY.items()
                if tmpl.required_stage <= stage and tid != "skip"
            ]
            # For each indication that appears at this stage (or "" if no branching)
            indications_at_stage = sorted(set(k[0] for k in visited_keys if k[1] == stage))
            if not indications_at_stage:
                indications_at_stage = [""]
            for ind in indications_at_stage:
                for tid in eligible_tids:
                    key = (ind, stage, tid)
                    if key not in visited_nodes and key not in ghost_nodes:
                        safe_ind = ind.replace(" ", "_").replace("-", "_")[:20]
                        safe_tid = tid.replace(" ", "_")
                        ghost_nodes[key] = f"ghost_i{safe_ind}_s{stage}_{safe_tid}"

    # Detect all indications and whether branching is present
    all_indications = sorted(set(k[0] for k in visited_nodes if k[0]))
    has_branching = len(all_indications) > 1

    # Helper: emit nodes for a given (indication, stage) group
    def _emit_nodes(indent: str, indication: str, stage: int) -> None:
        color = _STAGE_COLORS[min(stage, len(_STAGE_COLORS) - 1)]
        # Visited nodes (solid)
        for (ind, s, tid), nid in visited_nodes.items():
            if ind == indication and s == stage:
                short = tid.replace("_", " ")
                if len(short) > 18:
                    short = short[:16] + ".."
                dot_lines.append(f'{indent}{nid} [label="{short}", fillcolor="{color}"];')
        # Ghost nodes (faded)
        if show_full_graph:
            for (ind, s, tid), nid in ghost_nodes.items():
                if ind == indication and s == stage:
                    short = tid.replace("_", " ")
                    if len(short) > 18:
                        short = short[:16] + ".."
                    dot_lines.append(
                        f'{indent}{nid} [label="{short}", fillcolor="#F0F0F0", '
                        f'fontcolor="#AAAAAA", style="rounded,filled,dashed", color="#CCCCCC"];'
                    )

    # Group by (indication, stage) for nested subgraphs
    if has_branching:
        for ind_idx, indication in enumerate(all_indications):
            border_color = _INDICATION_BORDER_COLORS[ind_idx % len(_INDICATION_BORDER_COLORS)]
            short_ind = indication[:30] if len(indication) > 30 else indication
            dot_lines.append(f"  subgraph cluster_ind_{ind_idx} {{")
            dot_lines.append(f'    label="Indication: {short_ind}";')
            dot_lines.append(f'    style=bold; color="{border_color}"; fontsize=11; fontname="Helvetica Bold";')
            dot_lines.append('    penwidth=2;')

            stages_in_ind = sorted(set(k[1] for k in visited_nodes if k[0] == indication))
            # Include stages that only have ghost nodes
            if show_full_graph:
                stages_in_ind = sorted(set(stages_in_ind) | set(
                    k[1] for k in ghost_nodes if k[0] == indication
                ))
            for stage in stages_in_ind:
                stage_name = _STAGE_NAMES[min(stage, 4)]
                color = _STAGE_COLORS[min(stage, len(_STAGE_COLORS) - 1)]
                dot_lines.append(f"    subgraph cluster_ind{ind_idx}_s{stage} {{")
                dot_lines.append(f'      label="S{stage}: {stage_name}";')
                dot_lines.append(f'      style=filled; color="{color}"; fillcolor="{color}40";')
                dot_lines.append('      fontsize=9;')
                _emit_nodes("      ", indication, stage)
                dot_lines.append("    }")
            dot_lines.append("  }")
    else:
        # Single indication — group by stage only
        stages_present = sorted(set(k[1] for k in visited_nodes))
        if show_full_graph:
            stages_present = sorted(set(stages_present) | set(k[1] for k in ghost_nodes))
        for stage in stages_present:
            stage_name = _STAGE_NAMES[min(stage, 4)]
            color = _STAGE_COLORS[min(stage, len(_STAGE_COLORS) - 1)]
            dot_lines.append(f"  subgraph cluster_stage_{stage} {{")
            dot_lines.append(f'    label="Stage {stage}: {stage_name}";')
            dot_lines.append(f'    style=filled; color="{color}"; fillcolor="{color}40";')
            dot_lines.append('    fontsize=11; fontname="Helvetica Bold";')
            ind_for_stage = ""  # single-indication: empty string
            _emit_nodes("    ", ind_for_stage, stage)
            dot_lines.append("  }")

    dot_lines.append("")

    # Draw edges per trajectory (use consistent policy colours)
    for traj_idx, steps in enumerate(all_steps):
        label = labels[traj_idx] if traj_idx < len(labels) else f"Policy {traj_idx}"
        color = _policy_color(label) if label in POLICY_COLORS else _PATH_COLORS[traj_idx % len(_PATH_COLORS)]

        for i in range(len(steps) - 1):
            cur = steps[i]
            nxt = steps[i + 1]
            from_key = (cur["indication"], cur["stage"], cur["template_id"])
            to_key = (nxt["indication"], nxt["stage"], nxt["template_id"])
            from_nid = visited_nodes[from_key]
            to_nid = visited_nodes[to_key]

            edge_parts = []
            edge_style = "solid"
            gd = cur["gate_decision"]

            # Indication switch
            if cur["indication"] != nxt["indication"] and nxt["indication"]:
                edge_style = "dashed"
                short_target = nxt["indication"][:20]
                edge_parts.append(f"pivot -> {short_target}")
            elif gd and cur["stage"] != nxt["stage"]:
                edge_parts.append(gd)

            if show_rewards:
                edge_parts.append(f"R={cur['reward']:+.3f}")

            attrs = f'color="{color}", penwidth=2, style={edge_style}'
            if edge_parts:
                edge_label = "\\n".join(edge_parts)
                attrs += f', label="{edge_label}", fontcolor="{color}"'
            dot_lines.append(f"  {from_nid} -> {to_nid} [{attrs}];")

    # Legend
    dot_lines.append("")
    dot_lines.append("  subgraph cluster_legend {")
    dot_lines.append('    label="Legend"; style=dashed; color=gray;')
    for i, label in enumerate(labels[:len(all_steps)]):
        color = _policy_color(label) if label in POLICY_COLORS else _PATH_COLORS[i % len(_PATH_COLORS)]
        legend_id = f"legend_{i}"
        dot_lines.append(f'    {legend_id} [label="{label}", fillcolor="{color}40", shape=plaintext, fontcolor="{color}"];')
    if show_full_graph:
        dot_lines.append(f'    legend_ghost [label="not chosen", fillcolor="#F0F0F040", '
                         f'shape=plaintext, fontcolor="#AAAAAA"];')
    dot_lines.append("  }")

    dot_lines.append("}")
    return "\n".join(dot_lines)


# ---------------------------------------------------------------------------
# Sidebar filters (shared across views)
# ---------------------------------------------------------------------------

def _render_sidebar_filters(
    trajectories: list[Trajectory],
) -> list[Trajectory]:
    """Render sidebar filters and return filtered trajectory list."""

    all_policies = sorted(set(t.policy_name for t in trajectories))
    all_areas: set[str] = set()
    all_difficulties: set[str] = set()
    all_ind_counts: set[int] = set()
    for t in trajectories:
        brief = t.transitions[0].state.brief if t.transitions else None
        if brief:
            all_areas.add(_area_type(brief))
            all_difficulties.add(brief.scenario_difficulty)
            all_ind_counts.add(brief.num_indications)

    # When available options change (e.g. data source switch from Training →
    # Evaluation), force-reset all filter widgets.  Streamlit's `default`
    # parameter is only honoured on the very first render of a keyed widget;
    # after that, stored session_state always wins.  The reliable approach
    # is to SET session_state[key] directly *before* the widget renders.
    # We NEVER pass `default` to the multiselect (causes a warning when
    # session_state is also set); instead we always ensure session_state
    # has a value before the widget renders.
    sorted_areas = sorted(all_areas)
    sorted_diff = sorted(all_difficulties)
    sorted_inds = sorted(all_ind_counts)

    _prev_available = st.session_state.get("_available_policies")
    if _prev_available != tuple(all_policies):
        st.session_state["_available_policies"] = tuple(all_policies)
        st.session_state["filter_policies"] = list(all_policies)
        st.session_state["filter_areas"] = sorted_areas
        st.session_state["filter_diff"] = sorted_diff
        st.session_state["filter_ind_count"] = sorted_inds
        # Also clear inner-view multiselects that depend on filtered data
        for k in list(st.session_state.keys()):
            if k.startswith("ptree_") or k.startswith("h2h_"):
                del st.session_state[k]

    # Ensure session_state has values for first-ever render (no `default` needed)
    if "filter_policies" not in st.session_state:
        st.session_state["filter_policies"] = list(all_policies)
    if "filter_areas" not in st.session_state:
        st.session_state["filter_areas"] = sorted_areas
    if "filter_diff" not in st.session_state:
        st.session_state["filter_diff"] = sorted_diff
    if "filter_ind_count" not in st.session_state:
        st.session_state["filter_ind_count"] = sorted_inds

    st.sidebar.markdown("---")
    st.sidebar.header("Filters")
    st.sidebar.caption("Pre-filter trajectories across all views below.")

    # Policy filter with quick-select buttons
    st.sidebar.subheader("Policies")

    # Quick-select via radio — when it changes, programmatically update
    # the multiselect (since `default` is ignored after first render).
    quick = st.sidebar.radio(
        "Quick select",
        ["All", "Baselines", "Offline RL", "Online RL", "Sequence / LLM", "Custom"],
        index=0,
        horizontal=True,
        key="quick_policy_select",
    )

    _prev_quick = st.session_state.get("_prev_quick")
    if _prev_quick is not None and _prev_quick != quick and quick != "Custom":
        if quick == "All":
            st.session_state["filter_policies"] = list(all_policies)
        else:
            group_members = set(POLICY_GROUPS.get(quick, []))
            st.session_state["filter_policies"] = [
                p for p in all_policies if p in group_members
            ]
    st.session_state["_prev_quick"] = quick

    selected_policies = st.sidebar.multiselect(
        "Policies",
        all_policies,
        key="filter_policies",
    )
    if not selected_policies:
        selected_policies = all_policies

    # Area type filter (5 categories)
    area_labels = {a: _area_type_display(a) for a in sorted_areas}
    selected_areas = st.sidebar.multiselect(
        "Area Type",
        sorted_areas,
        format_func=lambda a: area_labels.get(a, a),
        key="filter_areas",
    )
    if not selected_areas:
        selected_areas = sorted_areas

    # Difficulty filter
    selected_diffs = st.sidebar.multiselect(
        "Difficulty", sorted_diff, key="filter_diff",
    )
    if not selected_diffs:
        selected_diffs = sorted_diff

    # Indication count filter
    selected_inds = st.sidebar.multiselect(
        "Indication count",
        sorted_inds,
        key="filter_ind_count",
    )
    if not selected_inds:
        selected_inds = sorted_inds

    # Apply filters
    policy_set = set(selected_policies)
    area_set = set(selected_areas)
    diff_set = set(selected_diffs)
    ind_set = set(selected_inds)

    filtered = [
        t for t in trajectories
        if _passes_filters(t, policy_set, area_set, diff_set, ind_set)
    ]

    n_filtered = len(filtered)
    n_total = len(trajectories)
    if n_filtered < n_total:
        st.sidebar.caption(f"Showing {n_filtered} / {n_total} trajectories")
    else:
        st.sidebar.caption(f"Showing all {n_total} trajectories")

    return filtered


# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(page_title="ProductExperimentSim", layout="wide")
    st.title("ProductExperimentSim Dashboard")

    # --- Sidebar ---
    st.sidebar.header("Data Source")

    default_path = "data/trajectories"
    for i, arg in enumerate(sys.argv):
        if arg == "--trajectories" and i + 1 < len(sys.argv):
            default_path = sys.argv[i + 1]

    traj_dir = st.sidebar.text_input("Trajectories path", value=default_path)
    traj_path = Path(traj_dir)

    # Data source selection
    data_source = st.sidebar.radio(
        "Data Source",
        ["Training (all policies)", "Evaluation (test products)"],
        help="Training = trajectories from data generation. Evaluation = trajectories from eval-policy on held-out test set.",
    )

    if data_source == "Training (all policies)":
        trajectories = _load_trajectories(traj_path, "trajectories.jsonl")
        source_label = "Training"
    else:
        trajectories = _load_trajectories(traj_path, "eval_trajectories.jsonl")
        source_label = "Evaluation"

    if not trajectories:
        if source_label == "Evaluation":
            st.warning(
                "No eval trajectories found. Run `sim eval-policy` first — "
                "it now saves eval trajectories automatically."
            )
        else:
            st.warning("No trajectories loaded. Generate them first with `sim generate-trajectories`.")
        return

    # Summary sidebar info
    policies = sorted(set(t.policy_name for t in trajectories))
    products = sorted(set(t.product_id for t in trajectories))

    st.sidebar.metric("Total trajectories", len(trajectories))
    st.sidebar.write(f"**Source:** {source_label}")
    st.sidebar.write(f"**Policies ({len(policies)}):** {', '.join(policies)}")
    st.sidebar.write(f"**Products:** {len(products)}")

    # --- Mode selection (above filters for quick access) ---
    view_modes = [
        "Single Trajectory",
        "Comparison",
        "Head-to-Head",
        "Program Tree",
        "By Area",
        "Reward Comparison",
    ]
    mode = st.sidebar.radio("View Mode", view_modes)

    # Apply filters
    filtered = _render_sidebar_filters(trajectories)
    if not filtered:
        st.warning("No trajectories match the current filters. Adjust sidebar filters.")
        return

    if mode == "Single Trajectory":
        _single_trajectory_view(filtered)
    elif mode == "Comparison":
        _comparison_view(filtered)
    elif mode == "Head-to-Head":
        _head_to_head_view(filtered)
    elif mode == "Program Tree":
        _program_tree_view(filtered)
    elif mode == "By Area":
        _by_area_view(filtered)
    elif mode == "Reward Comparison":
        _reward_comparison_view(filtered)


def _single_trajectory_view(trajectories: list[Trajectory]) -> None:
    """Detailed step-by-step view of a single trajectory with optional LLM summary."""
    policies = sorted(set(t.policy_name for t in trajectories))
    selected_policy = st.selectbox("Filter by Policy", ["All"] + policies)

    filtered = trajectories if selected_policy == "All" else [t for t in trajectories if t.policy_name == selected_policy]

    options = [
        f"{t.trajectory_id[:8]} | {t.policy_name} | {t.product_id[:8]} | R={t.total_reward:.2f}"
        for t in filtered
    ]
    if not options:
        st.info("No trajectories match the filter.")
        return

    selected_idx = st.selectbox("Select Trajectory", range(len(options)), format_func=lambda i: options[i])
    traj = filtered[selected_idx]

    # Summary metrics
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Policy", traj.policy_name)
    col2.metric("Total Reward", f"{traj.total_reward:.3f}")
    col3.metric("Steps", len(traj.transitions))
    col4.metric("Product", traj.product_id[:8])
    col5.metric("Terminated", traj.terminated_reason)

    # Product context
    brief = traj.transitions[0].state.brief if traj.transitions else None
    if brief:
        ctx1, ctx2, ctx3, ctx4 = st.columns(4)
        ctx1.metric("Difficulty", brief.scenario_difficulty)
        ctx2.metric("Market Size", f"{brief.estimated_market_size:,}")
        atype = _area_type_display(_area_type(brief))
        ctx3.metric("Area Type", atype)
        pop = traj.final_kpis.get("pop_benefit", 0)
        ctx4.metric("Pop. Benefit", f"{pop:,.0f}")
        if brief.indication_names and len(brief.indication_names) > 1:
            st.caption(f"Indications ({brief.num_indications}): {', '.join(brief.indication_names)}")
        if brief.scenario_description:
            st.caption(f"Scenario: {brief.scenario_description}")

    # LLM Summary
    st.subheader("AI Summary")
    if st.button("Generate LLM Summary", key="llm_summary"):
        with st.spinner("Generating summary..."):
            summary = _generate_llm_summary(traj)
        st.markdown(summary)
    else:
        st.caption("Click above to generate an AI summary of this trajectory.")

    # KPI charts
    st.subheader("KPI Evolution")
    series = _kpi_series(traj)

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("**Conversion & Churn Rates**")
        st.caption(
            "Conversion = patient/user activation rate (clinical: response rate) | "
            "Churn = customer/patient loss rate (clinical: dropout rate)"
        )
        rate_data = {
            "Quarter": series["quarter"],
            "Conversion Rate": series["conversion_rate"],
            "Churn Rate": series["churn_rate"],
        }
        st.line_chart(rate_data, x="Quarter", height=300)

    with col_right:
        st.markdown("**Revenue**")
        st.caption(
            "Stages 0-1: R&D only (no revenue). Stage 2: limited population (0.5x). "
            "Stage 3: broader access (1.0x). Stage 4: approval/market (5.0x). "
            "Costs apply at all stages."
        )
        rev_data = {"Quarter": series["quarter"], "Revenue": series["revenue"]}
        st.line_chart(rev_data, x="Quarter", height=300)

    # Pop. Benefit chart
    if any(v > 0 for v in series["pop_benefit"]):
        st.markdown("**Pop. Benefit**")
        st.caption("Market penetration: market_size x conversion_rate x stage_reach_factor")
        pop_data = {"Quarter": series["quarter"], "Pop. Benefit": series["pop_benefit"]}
        st.line_chart(pop_data, x="Quarter", height=250)

    # Step-by-step detail
    st.subheader("Step-by-Step Detail")
    for trans in traj.transitions:
        ind_label = ""
        current_ind = getattr(trans.state, "current_indication", "")
        if current_ind:
            ind_label = f" | {current_ind[:20]}"
        with st.expander(
            f"Step {trans.state.step} | Q{trans.state.current_quarter} | "
            f"Stage {trans.state.program_tree.current_stage}{ind_label} | "
            f"{trans.action.current_step.template_id} | R={trans.reward:.3f}"
        ):
            c1, c2 = st.columns(2)

            with c1:
                st.markdown("**State KPIs**")
                kpis = trans.state.current_kpis
                st.write(f"- Conversion: `{kpis.get('conversion_rate', 0):.4f}`")
                st.write(f"- Churn: `{kpis.get('churn_rate', 0):.4f}`")
                st.write(f"- Revenue: `{kpis.get('revenue', 0):.4f}`")
                st.write(f"- Market Size: `{kpis.get('market_size', 0):,.0f}`")
                st.write(f"- Budget remaining: `${trans.state.budget_remaining:,.2f}`")
                if current_ind:
                    st.write(f"- Indication: `{current_ind}`")

            with c2:
                st.markdown("**Action**")
                st.write(f"- Template: `{trans.action.current_step.template_id}`")
                st.write(f"- Rationale: {trans.action.current_step.rationale}")

                if trans.action.gate_decision:
                    gd = trans.action.gate_decision
                    color = {"go": "green", "no_go": "red", "pivot": "orange"}.get(gd.decision, "gray")
                    gd_text = f"**Gate Decision:** :{color}[{gd.decision}] — {gd.rationale}"
                    pivot_ind = getattr(gd, "pivot_target_indication", None)
                    if pivot_ind:
                        gd_text += f" (-> {pivot_ind})"
                    st.markdown(gd_text)

                if trans.action.future_plan:
                    st.markdown("**Future Plan:**")
                    for fp in trans.action.future_plan:
                        st.write(f"  - `{fp.template_id}`: {fp.rationale}")

            # Citations
            if trans.action.citations:
                st.markdown("**Citations:**")
                for cit in trans.action.citations:
                    qt = cit.quoted_text
                    st.write(f"  - [{cit.doc_id[:12]}] {qt[:100]}..." if len(qt) > 100 else f"  - [{cit.doc_id[:12]}] {qt}")

            # Evidence Documents
            if traj.docs_store:
                step_doc_ids = trans.next_state.docs_available if hasattr(trans, "next_state") else []
                if step_doc_ids:
                    with st.expander(f"Evidence Documents ({len(step_doc_ids)} docs)"):
                        for doc_id in step_doc_ids:
                            doc_data = traj.docs_store.get(doc_id)
                            if doc_data:
                                doc_type = doc_data.get("doc_type", "unknown")
                                icon = {
                                    "dashboard": "📊", "exec_memo": "📝",
                                    "support_digest": "🎧", "competitor_snippet": "🏢",
                                    "stage_gate_report": "🚦", "distractor": "⚠️",
                                }.get(doc_type, "📄")
                                st.markdown(f"**{icon} {doc_type}** `{doc_id[:12]}`")
                                st.text(doc_data.get("text", ""))
                                st.divider()

            oc = trans.outcome
            st.markdown(
                f"**Outcome:** "
                f"conv_delta: `{oc.conversion_delta:+.4f}` | "
                f"churn_delta: `{oc.churn_delta:+.4f}` | "
                f"rev_delta: `{oc.revenue_delta:+.4f}` | "
                f"reward: `{trans.reward:+.4f}`"
            )
            if oc.flags:
                st.warning(f"Flags: {', '.join(oc.flags)}")


def _comparison_view(trajectories: list[Trajectory]) -> None:
    """Scalable comparison of multiple policies using sortable dataframes."""
    import pandas as pd

    by_policy: dict[str, list[Trajectory]] = {}
    for t in trajectories:
        by_policy.setdefault(t.policy_name, []).append(t)

    selected_policies = st.multiselect(
        "Select Policies to Compare",
        sorted(by_policy.keys()),
        default=sorted(by_policy.keys()),
    )

    if not selected_policies:
        st.info("Select at least one policy.")
        return

    # Compute metrics for each policy
    rows = []
    for pol in selected_policies:
        m = _compute_policy_metrics(by_policy[pol])
        m["Policy"] = pol
        m["Group"] = _group_for_policy(pol)
        rows.append(m)

    df = pd.DataFrame(rows)
    # Reorder columns: Policy, Group first
    cols = ["Policy", "Group"] + [c for c in df.columns if c not in ("Policy", "Group")]
    df = df[cols]

    # --- Sortable summary table ---
    st.subheader("Policy Summary")
    st.caption("Click column headers to sort. Scroll horizontally if needed.")

    # Format numeric columns
    format_dict = {
        "Mean Reward": "{:.3f}",
        "Std Reward": "{:.3f}",
        "Mean Steps": "{:.1f}",
        "Conv Improve %": "{:.1f}",
        "Churn Reduce %": "{:.1f}",
        "Final Revenue": "${:,.0f}",
        "Pop. Benefit": "{:,.0f}",
        "Profit": "{:.2f}",
        "Gate Accuracy": "{:.2f}",
        "Coherence": "{:.2f}",
        "Diversity": "{:.2f}",
        "Citation %": "{:.0%}",
    }
    st.dataframe(
        df.style.format(format_dict, na_rep="N/A"),
        use_container_width=True,
        hide_index=True,
        height=min(40 * len(df) + 40, 600),
    )

    # --- Ranking by selected metric ---
    st.subheader("Ranking")
    metric_options = [
        "Mean Reward", "Conv Improve %", "Churn Reduce %", "Final Revenue",
        "Pop. Benefit", "Profit", "Gate Accuracy", "Coherence",
    ]
    rank_metric = st.selectbox("Rank by", metric_options, index=0)
    ranked = df.sort_values(rank_metric, ascending=False).reset_index(drop=True)
    ranked.index = ranked.index + 1
    ranked.index.name = "Rank"
    best_val = ranked[rank_metric].iloc[0] if len(ranked) > 0 else 0
    ranked["Delta from Best"] = ranked[rank_metric] - best_val
    display_cols = ["Policy", "Group", rank_metric, "Delta from Best"]
    st.dataframe(ranked[display_cols], use_container_width=True, height=min(40 * len(ranked) + 40, 400))

    # --- Metric bar chart (matplotlib for good control with many policies) ---
    st.subheader("Metric Comparison")
    chart_metric = st.selectbox(
        "Chart metric",
        metric_options,
        index=0,
        key="chart_metric",
    )

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(max(8, len(selected_policies) * 0.7), 5))
    sorted_df = df.sort_values(chart_metric, ascending=True)
    colors = [_policy_color(p) for p in sorted_df["Policy"]]
    bars = ax.barh(sorted_df["Policy"], sorted_df[chart_metric], color=colors, edgecolor="white", linewidth=0.5)
    for bar, val in zip(bars, sorted_df[chart_metric]):
        fmt = f"{val:.2f}" if abs(val) < 1000 else f"{val:,.0f}"
        ax.text(bar.get_width() + 0.01 * abs(ax.get_xlim()[1] - ax.get_xlim()[0]),
                bar.get_y() + bar.get_height() / 2, fmt,
                va="center", fontsize=8)
    ax.set_xlabel(chart_metric, fontsize=10)
    ax.set_title(f"{chart_metric} by Policy", fontsize=12, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # --- KPI comparison charts ---
    st.subheader("KPI Evolution (averaged across trajectories)")

    for kpi_name, kpi_label, kpi_desc in [
        ("conversion_rate", "Conversion Rate", "Patient response / user activation rate"),
        ("churn_rate", "Churn Rate", "Patient dropout / customer loss rate"),
        ("revenue", "Revenue", "Stage-gated: 0 at R&D, 0.5x at Beta, 1.0x at Launch, 5.0x post-approval"),
        ("pop_benefit", "Pop. Benefit", "Market penetration: market_size x conversion x stage_reach"),
    ]:
        st.markdown(f"**{kpi_label}** — _{kpi_desc}_")

        chart_data: dict[str, list[float]] = {}
        max_len = 0

        for pol in selected_policies:
            all_series = [_kpi_series(t)[kpi_name] for t in by_policy[pol]]
            max_t_len = max(len(s) for s in all_series)
            max_len = max(max_len, max_t_len)

            padded = []
            for s in all_series:
                padded.append(s + [s[-1]] * (max_t_len - len(s)) if s else [0] * max_t_len)
            avg = [float(np.mean([p[i] for p in padded])) for i in range(max_t_len)]
            chart_data[pol] = avg

        for k in chart_data:
            while len(chart_data[k]) < max_len:
                chart_data[k].append(chart_data[k][-1] if chart_data[k] else 0)

        st.line_chart(chart_data, height=250)

    # --- Action distribution ---
    st.subheader("Action Distribution by Policy")
    cols = st.columns(min(len(selected_policies), 3))
    for idx, pol in enumerate(selected_policies):
        col = cols[idx % len(cols)]
        with col:
            trajs = by_policy[pol]
            action_counts: dict[str, int] = {}
            total_actions = 0
            for t in trajs:
                for trans in t.transitions:
                    tid = trans.action.current_step.template_id
                    action_counts[tid] = action_counts.get(tid, 0) + 1
                    total_actions += 1

            sorted_actions = dict(sorted(action_counts.items(), key=lambda x: -x[1]))
            st.markdown(f"**{pol}** ({total_actions} actions)")
            st.bar_chart(sorted_actions, height=200)

    # --- Gate decision comparison ---
    st.subheader("Gate Decision Comparison")
    gate_rows = []
    for pol in selected_policies:
        gate_counts = {"go": 0, "no_go": 0, "pivot": 0, "none": 0}
        for t in by_policy[pol]:
            for trans in t.transitions:
                if trans.action.gate_decision:
                    d = trans.action.gate_decision.decision
                    gate_counts[d] = gate_counts.get(d, 0) + 1
                else:
                    gate_counts["none"] += 1

        gate_rows.append({
            "Policy": pol,
            "Go": gate_counts["go"],
            "No-Go (terminate)": gate_counts["no_go"],
            "Pivot": gate_counts["pivot"],
            "No Decision": gate_counts["none"],
            "Total Steps": sum(gate_counts.values()),
        })
    st.dataframe(pd.DataFrame(gate_rows), use_container_width=True, hide_index=True)


def _head_to_head_view(trajectories: list[Trajectory]) -> None:
    """Compare multiple policies on the same product.

    Supports selecting N policies. When 'optimal' is available it is
    pre-selected as the reference so you can see how learned policies
    compare to the beam-search baseline.
    """
    import pandas as pd

    by_product: dict[str, list[Trajectory]] = {}
    for t in trajectories:
        by_product.setdefault(t.product_id, []).append(t)

    # Product selector
    product_options = sorted(by_product.keys())
    if not product_options:
        st.info("No trajectories available.")
        return

    def _product_label(pid: str) -> str:
        trajs = by_product[pid]
        brief = trajs[0].transitions[0].state.brief if trajs and trajs[0].transitions else None
        policies = sorted(set(t.policy_name for t in trajs))
        n_pol = len(policies)
        if brief:
            atype = _area_type_display(_area_type(brief))
            return f"{pid[:8]} | {atype} | {n_pol} policies"
        return f"{pid[:8]} | {n_pol} policies"

    selected_prod_idx = st.selectbox(
        "Select Product",
        range(len(product_options)),
        format_func=lambda i: _product_label(product_options[i]),
    )
    product_id = product_options[selected_prod_idx]
    prod_trajs = by_product[product_id]

    available_policies = sorted(set(t.policy_name for t in prod_trajs))
    if len(available_policies) < 2:
        st.warning("Need at least 2 policies for this product to compare.")
        return

    # Default selection: optimal (if present) + first other policy
    defaults = []
    if "optimal" in available_policies:
        defaults.append("optimal")
    for p in available_policies:
        if p not in defaults:
            defaults.append(p)
            if len(defaults) >= 2:
                break

    # Reset when available options change (product or data source switch)
    _prev_h2h_opts = st.session_state.get("_h2h_available")
    if _prev_h2h_opts != tuple(available_policies):
        st.session_state["_h2h_available"] = tuple(available_policies)
        st.session_state["h2h_policies"] = list(defaults)
    if "h2h_policies" not in st.session_state:
        st.session_state["h2h_policies"] = list(defaults)

    selected_policies = st.multiselect(
        "Policies to compare",
        available_policies,
        key="h2h_policies",
    )

    if len(selected_policies) < 2:
        st.info("Select at least 2 policies to compare.")
        return

    # Pick one trajectory per policy for this product
    policy_trajs: dict[str, Trajectory] = {}
    for pol in selected_policies:
        traj = next((t for t in prod_trajs if t.policy_name == pol), None)
        if traj:
            policy_trajs[pol] = traj

    if len(policy_trajs) < 2:
        st.warning("Could not find trajectories for selected policies on this product.")
        return

    # --- Metrics table ---
    st.subheader("Metrics Comparison")

    metric_keys = [
        "Mean Reward", "Conv Improve %", "Churn Reduce %", "Final Revenue",
        "Pop. Benefit", "Profit", "Gate Accuracy", "Coherence", "Diversity",
    ]

    all_metrics: dict[str, dict[str, float]] = {}
    for pol, traj in policy_trajs.items():
        all_metrics[pol] = _compute_policy_metrics([traj])

    # Reference policy for delta column: optimal if present, else first
    ref_policy = "optimal" if "optimal" in policy_trajs else selected_policies[0]

    rows = []
    for key in metric_keys:
        row: dict[str, object] = {"Metric": key}
        ref_val = all_metrics[ref_policy].get(key, 0.0)
        for pol in selected_policies:
            val = all_metrics[pol].get(key, 0.0)
            row[pol] = round(val, 4)
        # Delta column for each non-reference policy
        for pol in selected_policies:
            if pol != ref_policy:
                val = all_metrics[pol].get(key, 0.0)
                row[f"\u0394 {pol} vs {ref_policy}"] = round(val - ref_val, 4)
        rows.append(row)

    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # --- KPI timelines (all policies overlaid) ---
    st.subheader("KPI Evolution")

    all_series: dict[str, dict[str, list[float]]] = {}
    for pol, traj in policy_trajs.items():
        all_series[pol] = _kpi_series(traj)

    for kpi_name, kpi_label in [
        ("conversion_rate", "Conversion Rate"),
        ("churn_rate", "Churn Rate"),
        ("revenue", "Revenue"),
        ("pop_benefit", "Pop. Benefit"),
    ]:
        series_lists = {pol: all_series[pol][kpi_name] for pol in selected_policies if pol in all_series}
        max_len = max(len(s) for s in series_lists.values()) if series_lists else 0

        chart_data: dict[str, list[float]] = {}
        for pol, s in series_lists.items():
            padded = s + [s[-1]] * (max_len - len(s)) if s else [0.0] * max_len
            chart_data[pol] = padded

        st.markdown(f"**{kpi_label}**")
        st.line_chart(chart_data, height=200)

    # --- Stage progression ---
    st.subheader("Stage Progression")
    stage_data: dict[str, list[int]] = {}
    max_stage_len = 0
    for pol, traj in policy_trajs.items():
        stages = [tr.state.program_tree.current_stage for tr in traj.transitions]
        if traj.transitions:
            stages.append(traj.transitions[-1].next_state.program_tree.current_stage)
        stage_data[pol] = stages
        max_stage_len = max(max_stage_len, len(stages))

    for pol in stage_data:
        while len(stage_data[pol]) < max_stage_len:
            stage_data[pol].append(stage_data[pol][-1] if stage_data[pol] else 0)

    st.line_chart(stage_data, height=200)

    # --- Action sequence comparison ---
    st.subheader("Action Sequences")
    for pol, traj in policy_trajs.items():
        actions = [tr.action.current_step.template_id for tr in traj.transitions]
        gates = []
        for tr in traj.transitions:
            if tr.action.gate_decision:
                gates.append(tr.action.gate_decision.decision)
            else:
                gates.append("-")
        action_str = " → ".join(
            f"{a.replace('_', ' ')} ({g})" for a, g in zip(actions, gates)
        )
        st.markdown(f"**{pol}** ({len(actions)} steps): {action_str}")


def _program_tree_view(trajectories: list[Trajectory]) -> None:
    """Interactive program tree visualization using Graphviz."""
    by_product: dict[str, list[Trajectory]] = {}
    for t in trajectories:
        by_product.setdefault(t.product_id, []).append(t)

    product_options = sorted(by_product.keys())
    if not product_options:
        st.info("No trajectories available.")
        return

    def _product_label(pid: str) -> str:
        trajs_for_pid = by_product[pid]
        brief = trajs_for_pid[0].transitions[0].state.brief if trajs_for_pid and trajs_for_pid[0].transitions else None
        if brief:
            atype = _area_type_display(_area_type(brief))
            difficulty = brief.scenario_difficulty
            return f"{pid[:8]} | {atype} | {difficulty} ({len(trajs_for_pid)} trajectories)"
        return f"{pid[:8]} ({len(trajs_for_pid)} trajectories)"

    display_options = [_product_label(pid) for pid in product_options]
    selected_idx = st.selectbox("Select Product", range(len(product_options)), format_func=lambda i: display_options[i])
    product_id = product_options[selected_idx]
    prod_trajs = by_product[product_id]

    # Policy filter — reset when available options change (product or data source switch)
    available_policies = sorted(set(t.policy_name for t in prod_trajs))
    _prev_ptree_opts = st.session_state.get("_ptree_available")
    if _prev_ptree_opts != tuple(available_policies):
        st.session_state["_ptree_available"] = tuple(available_policies)
        st.session_state["ptree_policies"] = list(available_policies)
    if "ptree_policies" not in st.session_state:
        st.session_state["ptree_policies"] = list(available_policies)

    selected_policies = st.multiselect(
        "Select Policies to Show", available_policies,
        key="ptree_policies",
    )

    if not selected_policies:
        st.info("Select at least one policy.")
        return

    filtered_trajs = [t for t in prod_trajs if t.policy_name in selected_policies]
    labels = [t.policy_name for t in filtered_trajs]

    # Show indication info
    brief = prod_trajs[0].transitions[0].state.brief if prod_trajs and prod_trajs[0].transitions else None
    if brief and brief.num_indications > 1:
        st.info(f"This product has **{brief.num_indications} indications**: {', '.join(brief.indication_names)}. "
                "Indication clusters are shown as bordered groups in the tree. "
                "Dashed edges indicate indication switches (pivots).")

    # Tree controls
    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns(3)
    with ctrl_col1:
        tree_layout = st.radio(
            "Layout",
            ["Combined (overlay)", "Side-by-Side"],
            horizontal=True,
            key="tree_layout",
        )
    with ctrl_col2:
        show_full = st.checkbox(
            "Show full action space",
            value=False,
            key="tree_full_graph",
            help="Show faded nodes for actions that were available but not chosen.",
        )
    with ctrl_col3:
        show_rewards = st.checkbox(
            "Show step rewards",
            value=False,
            key="tree_show_rewards",
            help="Annotate edges with the reward earned at each step.",
        )

    dot_kwargs = dict(show_full_graph=show_full, show_rewards=show_rewards)

    if tree_layout == "Combined (overlay)":
        st.subheader(f"Program Tree — Product {product_id[:8]}")
        caption = (
            "Each coloured path is a different policy. "
            "Gate decisions (go/no_go/pivot) are labelled on stage transitions. "
            "Dashed edges = indication switch."
        )
        if show_full:
            caption += " Faded dashed nodes = available but not chosen."
        st.caption(caption)

        try:
            dot_str = _build_graphviz_dot(filtered_trajs, labels, **dot_kwargs)
            st.graphviz_chart(dot_str, use_container_width=True)
        except Exception as e:
            st.warning(f"Could not render interactive tree: {e}")
    else:
        # Side-by-side: one tree per policy
        st.subheader(f"Side-by-Side Trees — Product {product_id[:8]}")
        caption = (
            "Individual program trees per policy for direct visual comparison. "
            "Nodes are grouped by stage; edges show the action sequence."
        )
        if show_full:
            caption += " Faded dashed nodes = available but not chosen."
        st.caption(caption)

        n_cols = min(len(filtered_trajs), 3)
        cols = st.columns(n_cols)
        for idx, traj in enumerate(filtered_trajs):
            col = cols[idx % n_cols]
            with col:
                pol = traj.policy_name
                reward_str = f"{traj.total_reward:.3f}"
                st.markdown(f"**{pol}** (R={reward_str}, {len(traj.transitions)} steps)")
                try:
                    dot_str = _build_graphviz_dot([traj], [pol], **dot_kwargs)
                    st.graphviz_chart(dot_str, use_container_width=True)
                except Exception as e:
                    st.warning(f"Could not render tree for {pol}: {e}")

    # --- Node detail panel ---
    st.subheader("Step Detail")
    step_options = []
    step_refs: list[tuple[Trajectory, int]] = []
    for t in filtered_trajs:
        for i, trans in enumerate(t.transitions):
            ind = getattr(trans.state, "current_indication", "")
            ind_str = f" | {ind[:15]}" if ind else ""
            label = (
                f"{t.policy_name} | Step {i} | Q{trans.state.current_quarter} | "
                f"S{trans.state.program_tree.current_stage}{ind_str} | "
                f"{trans.action.current_step.template_id}"
            )
            step_options.append(label)
            step_refs.append((t, i))

    if step_options:
        sel = st.selectbox("Select step", range(len(step_options)), format_func=lambda i: step_options[i])
        traj, step_i = step_refs[sel]
        trans = traj.transitions[step_i]

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**KPI Snapshot**")
            kpis = trans.state.current_kpis
            st.write(f"- Conv: `{kpis.get('conversion_rate', 0):.4f}`")
            st.write(f"- Churn: `{kpis.get('churn_rate', 0):.4f}`")
            st.write(f"- Revenue: `{kpis.get('revenue', 0):.4f}`")
            st.write(f"- Budget: `${trans.state.budget_remaining:,.0f}`")
        with c2:
            st.markdown("**Outcome Deltas**")
            oc = trans.outcome
            st.write(f"- Conv delta: `{oc.conversion_delta:+.4f}`")
            st.write(f"- Churn delta: `{oc.churn_delta:+.4f}`")
            st.write(f"- Rev delta: `{oc.revenue_delta:+.4f}`")
            st.write(f"- Reward: `{trans.reward:+.4f}`")
        with c3:
            st.markdown("**Decision**")
            if trans.action.gate_decision:
                gd = trans.action.gate_decision
                st.write(f"- Gate: **{gd.decision}**")
                st.write(f"- Rationale: {gd.rationale[:80]}")
                pivot_ind = getattr(gd, "pivot_target_indication", None)
                if pivot_ind:
                    st.write(f"- Pivot to: {pivot_ind}")
            else:
                st.write("- No gate decision")

        # Evidence docs for this step
        if traj.docs_store:
            doc_ids = trans.next_state.docs_available if hasattr(trans, "next_state") else []
            if doc_ids:
                with st.expander(f"Evidence Documents ({len(doc_ids)})"):
                    for doc_id in doc_ids:
                        doc_data = traj.docs_store.get(doc_id)
                        if doc_data:
                            st.markdown(f"**{doc_data.get('doc_type', '?')}** `{doc_id[:12]}`")
                            st.text(doc_data.get("text", "")[:500])
                            st.divider()

    # Summary table for selected trajectories
    st.subheader("Trajectory Summary")
    rows = []
    for t in filtered_trajs:
        final_stage = t.transitions[-1].next_state.program_tree.current_stage if t.transitions else 0
        final_ind = getattr(t.transitions[-1].next_state, "current_indication", "") if t.transitions else ""
        # Count indication switches
        ind_switches = 0
        for j in range(1, len(t.transitions)):
            prev_ind = getattr(t.transitions[j - 1].state, "current_indication", "")
            cur_ind = getattr(t.transitions[j].state, "current_indication", "")
            if prev_ind and cur_ind and prev_ind != cur_ind:
                ind_switches += 1
        row = {
            "Policy": t.policy_name,
            "Reward": f"{t.total_reward:.3f}",
            "Steps": len(t.transitions),
            "Final Stage": f"{final_stage} ({_STAGE_NAMES[min(final_stage, 4)]})",
            "Terminated": t.terminated_reason,
        }
        if brief and brief.num_indications > 1:
            short_ind = final_ind[:25] if final_ind else "N/A"
            row["Final Indication"] = short_ind
            row["Ind. Switches"] = ind_switches
        rows.append(row)
    st.dataframe(rows, use_container_width=True, hide_index=True)

    # Stage progression timeline
    st.subheader("Stage Progression Over Steps")
    st.caption("Shows how each policy's stage changes over time. Pivot causes stage regression (e.g. 4->2).")
    stage_data: dict[str, list[int]] = {}
    max_steps = 0
    for t in filtered_trajs:
        stages = [trans.state.program_tree.current_stage for trans in t.transitions]
        if t.transitions:
            stages.append(t.transitions[-1].next_state.program_tree.current_stage)
        stage_data[t.policy_name] = stages
        max_steps = max(max_steps, len(stages))

    for k in stage_data:
        while len(stage_data[k]) < max_steps:
            stage_data[k].append(stage_data[k][-1] if stage_data[k] else 0)

    st.line_chart(stage_data, height=250)


def _by_area_view(trajectories: list[Trajectory]) -> None:
    """Group and compare results by product area (clinical analogue: therapeutic area)."""
    import pandas as pd

    # Group trajectories by area type (5 categories)
    by_area: dict[str, list[Trajectory]] = {}
    for t in trajectories:
        brief = t.transitions[0].state.brief if t.transitions else None
        area = _area_type(brief)
        by_area.setdefault(area, []).append(t)

    if not by_area:
        st.info("No trajectories with area data.")
        return

    # Area type selector
    areas = sorted(by_area.keys())
    selected_areas = st.multiselect(
        "Filter by Area Type", areas, default=areas,
        format_func=_area_type_display,
    )

    if not selected_areas:
        st.info("Select at least one area.")
        return

    # Overview table: per-area summary with difficulty breakdown
    st.subheader("Area Overview")
    st.caption(
        "Each area groups products with similar strategic context. "
        "Difficulty reflects product viability (easy=high viability, hard=low viability). "
        "Clinical analogue: area = therapeutic area / indication."
    )
    overview_rows = []
    for area in selected_areas:
        trajs = by_area[area]
        n_products = len(set(t.product_id for t in trajs))
        # Difficulty distribution
        diff_counts: dict[str, int] = {}
        for t in trajs:
            brief = t.transitions[0].state.brief if t.transitions else None
            d = brief.scenario_difficulty if brief else "unknown"
            diff_counts[d] = diff_counts.get(d, 0) + 1
        diff_str = ", ".join(f"{k}: {v}" for k, v in sorted(diff_counts.items()))

        overview_rows.append({
            "Area Type": _area_type_display(area),
            "Products": n_products,
            "Trajectories": len(trajs),
            "Difficulty Distribution": diff_str,
        })
    st.dataframe(pd.DataFrame(overview_rows), use_container_width=True, hide_index=True)

    # Per-area policy comparison
    for area in selected_areas:
        st.subheader(f"Area: {_area_type_display(area)}")
        trajs = by_area[area]

        by_policy: dict[str, list[Trajectory]] = {}
        for t in trajs:
            by_policy.setdefault(t.policy_name, []).append(t)

        rows = []
        for pol, pol_trajs in sorted(by_policy.items()):
            rewards = [t.total_reward for t in pol_trajs]
            pop_vals = [t.final_kpis.get("pop_benefit", 0) for t in pol_trajs]
            conv_imps = []
            for t in pol_trajs:
                if t.transitions:
                    start = t.transitions[0].state.current_kpis
                    final = t.final_kpis
                    s_cv = start.get("conversion_rate", 0.01)
                    conv_imps.append((final.get("conversion_rate", 0) - s_cv) / max(abs(s_cv), 0.001))

            term_counts: dict[str, int] = {}
            for t in pol_trajs:
                term_counts[t.terminated_reason] = term_counts.get(t.terminated_reason, 0) + 1

            rows.append({
                "Policy": pol,
                "N": len(pol_trajs),
                "Mean Reward": float(np.mean(rewards)),
                "Conv Improve %": float(np.mean(conv_imps) * 100) if conv_imps else 0.0,
                "Pop. Benefit": float(np.mean(pop_vals)),
                "No-Go": term_counts.get("no_go_termination", 0),
                "Quarter Limit": term_counts.get("quarter_limit_reached", 0),
            })

        area_df = pd.DataFrame(rows)
        st.dataframe(
            area_df.style.format({
                "Mean Reward": "{:.3f}",
                "Conv Improve %": "{:.1f}",
                "Pop. Benefit": "{:,.0f}",
            }, na_rep="N/A"),
            use_container_width=True,
            hide_index=True,
        )

        # Reward chart per policy (horizontal bars)
        import matplotlib.pyplot as plt
        chart_data_sorted = sorted(
            [(pol, float(np.mean([t.total_reward for t in pol_trajs])))
             for pol, pol_trajs in by_policy.items()],
            key=lambda x: x[1],
        )
        if chart_data_sorted:
            fig, ax = plt.subplots(figsize=(6, max(3, len(chart_data_sorted) * 0.4)))
            pols = [x[0] for x in chart_data_sorted]
            vals = [x[1] for x in chart_data_sorted]
            colors = [_policy_color(p) for p in pols]
            ax.barh(pols, vals, color=colors, edgecolor="white", linewidth=0.5)
            ax.set_xlabel("Mean Reward")
            ax.set_title(f"Mean Reward — {_area_type_display(area)}", fontsize=11, fontweight="bold")
            ax.grid(axis="x", alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()


def _reward_comparison_view(trajectories: list[Trajectory]) -> None:
    """Compare IRL-learned reward vs hand-coded reward."""
    import matplotlib.pyplot as plt
    import pandas as pd

    # Check if IRL reward model exists
    irl_model_path = Path("data/models/irl_reward.pt")
    if not irl_model_path.exists():
        st.info(
            "No IRL reward model found. Train one with:\n\n"
            "```bash\n"
            "uv run sim train-irl\n"
            "```\n\n"
            "Or run the full pipeline: `uv run sim train-all`"
        )
        return

    # Load IRL model
    import torch
    import torch.nn.functional as F
    from productsim.training.irl_reward import IRLRewardModel
    from productsim.training.features import featurize_state
    from productsim.sim.action_registry import NUM_ACTIONS, template_to_index

    st.subheader("Reward Comparison: Hand-Coded vs IRL")
    st.caption(
        "Compares the hand-crafted reward signal with the reward learned via "
        "Maximum Entropy Inverse RL from expert demonstrations."
    )

    # Load model
    model = IRLRewardModel()
    model.load_state_dict(torch.load(irl_model_path, weights_only=True))
    model.eval()

    # Show saved comparison metrics if available
    metrics_path = Path("data/models/irl_reward_comparison.json")
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text())
        c1, c2, c3 = st.columns(3)
        c1.metric("Pearson Correlation", f"{metrics.get('correlation', 0):.4f}")
        c2.metric("Rank Agreement", f"{metrics.get('rank_agreement', 0):.4f}")
        c3.metric("Expert Gap", f"{metrics.get('expert_gap', 0):.4f}")

    # Compute per-step IRL rewards for current trajectories
    hand_rewards = []
    irl_rewards = []
    policy_labels = []

    for traj in trajectories:
        for trans in traj.transitions:
            hand_rewards.append(trans.reward)
            policy_labels.append(traj.policy_name)

            state_feats = featurize_state(trans.state)
            action_idx = template_to_index(trans.action.current_step.template_id)
            s_t = torch.tensor(state_feats, dtype=torch.float32).unsqueeze(0)
            a_t = F.one_hot(torch.tensor([action_idx], dtype=torch.long), NUM_ACTIONS).float()
            with torch.no_grad():
                irl_r = model(s_t, a_t).item()
            irl_rewards.append(irl_r)

    if not hand_rewards:
        st.warning("No transitions to compare.")
        return

    hand_arr = np.array(hand_rewards)
    irl_arr = np.array(irl_rewards)

    # Scatter plot: hand-coded vs IRL
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    unique_policies = sorted(set(policy_labels))
    for pol in unique_policies:
        mask = np.array([p == pol for p in policy_labels])
        ax.scatter(
            hand_arr[mask], irl_arr[mask],
            label=pol, color=_policy_color(pol),
            alpha=0.5, s=10, edgecolors="none",
        )
    ax.set_xlabel("Hand-Coded Reward", fontsize=10)
    ax.set_ylabel("IRL Reward", fontsize=10)
    ax.set_title("Per-Step: Hand-Coded vs IRL Reward", fontsize=11, fontweight="bold")
    if len(unique_policies) <= 8:
        ax.legend(fontsize=7, loc="best", markerscale=2)
    ax.grid(alpha=0.3)
    # Fit line
    if np.std(hand_arr) > 1e-8 and np.std(irl_arr) > 1e-8:
        z = np.polyfit(hand_arr, irl_arr, 1)
        p = np.poly1d(z)
        x_line = np.linspace(hand_arr.min(), hand_arr.max(), 100)
        ax.plot(x_line, p(x_line), "k--", alpha=0.5, linewidth=1)
        corr = float(np.corrcoef(hand_arr, irl_arr)[0, 1])
        ax.text(0.05, 0.95, f"r = {corr:.3f}", transform=ax.transAxes,
                fontsize=9, va="top", bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

    # Trajectory-level comparison
    ax2 = axes[1]
    traj_hand = []
    traj_irl = []
    traj_policies = []
    for traj in trajectories:
        traj_hand.append(traj.total_reward)
        # Sum IRL rewards for this trajectory
        irl_total = 0.0
        for trans in traj.transitions:
            state_feats = featurize_state(trans.state)
            action_idx = template_to_index(trans.action.current_step.template_id)
            s_t = torch.tensor(state_feats, dtype=torch.float32).unsqueeze(0)
            a_t = F.one_hot(torch.tensor([action_idx], dtype=torch.long), NUM_ACTIONS).float()
            with torch.no_grad():
                irl_total += model(s_t, a_t).item()
        traj_irl.append(irl_total)
        traj_policies.append(traj.policy_name)

    for pol in unique_policies:
        mask = np.array([p == pol for p in traj_policies])
        if mask.any():
            ax2.scatter(
                np.array(traj_hand)[mask], np.array(traj_irl)[mask],
                label=pol, color=_policy_color(pol),
                alpha=0.7, s=40, edgecolors="white", linewidth=0.5,
            )
    ax2.set_xlabel("Hand-Coded Total Reward", fontsize=10)
    ax2.set_ylabel("IRL Total Reward", fontsize=10)
    ax2.set_title("Per-Trajectory: Total Reward Comparison", fontsize=11, fontweight="bold")
    if len(unique_policies) <= 8:
        ax2.legend(fontsize=7, loc="best", markerscale=1.5)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Per-policy breakdown table
    st.subheader("Per-Policy IRL Reward Breakdown")
    breakdown_rows = []
    by_policy: dict[str, list[int]] = {}
    for i, pol in enumerate(policy_labels):
        by_policy.setdefault(pol, []).append(i)

    for pol in sorted(by_policy.keys()):
        idxs = by_policy[pol]
        h = hand_arr[idxs]
        r = irl_arr[idxs]
        if np.std(h) > 1e-8 and np.std(r) > 1e-8:
            corr = float(np.corrcoef(h, r)[0, 1])
        else:
            corr = 0.0
        breakdown_rows.append({
            "Policy": pol,
            "Steps": len(idxs),
            "Mean Hand Reward": float(np.mean(h)),
            "Mean IRL Reward": float(np.mean(r)),
            "Correlation": corr,
        })

    bd_df = pd.DataFrame(breakdown_rows)
    st.dataframe(
        bd_df.style.format({
            "Mean Hand Reward": "{:.4f}",
            "Mean IRL Reward": "{:.4f}",
            "Correlation": "{:.3f}",
        }),
        use_container_width=True,
        hide_index=True,
    )


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    main()
