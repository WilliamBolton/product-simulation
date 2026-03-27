"""State featurization: convert State to fixed-size float vector (v2 with area types)."""

from __future__ import annotations

import numpy as np

from productsim.schemas.state import State
from productsim.sim.action_registry import ALL_TEMPLATE_IDS, NUM_ACTIONS

STATE_DIM = 86

_CATEGORIES = ["saas", "ecommerce", "mobile_app", "marketplace", "fintech"]
_AREA_TYPES = [
    "growth_saas", "mass_consumer", "sticky_enterprise",
    "viral_mobile", "regulated_fintech",
]


def featurize_state(state: State) -> np.ndarray:
    """Convert a State to a fixed-size float vector of dimension STATE_DIM."""
    features: list[float] = []

    # KPI features (3)
    features.append(state.current_kpis.get("conversion_rate", 0.0))
    features.append(state.current_kpis.get("churn_rate", 0.0))
    features.append(state.current_kpis.get("revenue", 0.0) / 1_000_000.0)  # real currency, normalized

    # Time-to-market proxy (1)
    quarter_limit = state.brief.quarter_limit
    features.append(state.current_quarter / max(quarter_limit, 1))

    # Budget fraction (1)
    budget_frac = state.budget_remaining / max(state.brief.budget_limit, 1.0)
    features.append(budget_frac)

    # Quarter fraction (1)
    features.append(state.current_quarter / max(quarter_limit, 1))

    # Category one-hot (5)
    cat_onehot = [0.0] * len(_CATEGORIES)
    if state.brief.category in _CATEGORIES:
        cat_onehot[_CATEGORIES.index(state.brief.category)] = 1.0
    features.extend(cat_onehot)

    # Area type one-hot (5)
    from productsim.schemas.product import CATEGORY_TO_AREA
    area_type = CATEGORY_TO_AREA.get(state.brief.category, "")
    area_onehot = [0.0] * len(_AREA_TYPES)
    if area_type in _AREA_TYPES:
        area_onehot[_AREA_TYPES.index(area_type)] = 1.0
    features.extend(area_onehot)

    # Number of segments (1)
    features.append(state.brief.num_segments / 4.0)

    # Current stage (1)
    current_stage = state.program_tree.current_stage
    features.append(current_stage / 4.0)

    # Actions taken fraction (1)
    features.append(len(state.actions_taken) / max(quarter_limit, 1))

    # Action history mask (NUM_ACTIONS = 12)
    history_mask = [
        1.0 if tid in state.actions_taken else 0.0
        for tid in ALL_TEMPLATE_IDS
    ]
    features.extend(history_mask)

    # Gate history (5: one per stage)
    for stage in range(5):
        gate_val = 0.0
        gate_dec = state.program_tree.gate_history.get(stage, None)
        if gate_dec == "go":
            gate_val = 1.0
        elif gate_dec in ("no_go", "pivot"):
            gate_val = 2.0
        features.append(gate_val / 2.0)

    # Market size growth ratio (current / initial estimate) (1)
    features.append(state.current_kpis.get("market_size", state.brief.estimated_market_size) / max(state.brief.estimated_market_size, 1))

    # Pop benefit penetration fraction (1)
    pop_benefit = state.current_kpis.get("pop_benefit", 0.0)
    est_market = max(state.brief.estimated_market_size, 1)
    features.append(pop_benefit / est_market)

    # Profit (normalized) (1)
    features.append(state.current_kpis.get("profit", 0.0) / 1_000_000.0)

    # Cumulative revenue (normalized) (1)
    features.append(state.current_kpis.get("cumulative_revenue", 0.0) / 1_000_000.0)

    # Cumulative pop benefit (normalized) (1)
    features.append(
        state.current_kpis.get("cumulative_pop_benefit", 0.0)
        / max(state.brief.estimated_market_size * state.brief.quarter_limit, 1)
    )

    # Indication features (6)
    num_indications = max(state.brief.num_indications, 1)
    indication_names = state.brief.indication_names
    ind_stages = state.program_tree.indication_stages

    # 1. Current indication index (normalized, 0 when no indication at stage 0)
    current_ind = state.current_indication
    if current_ind and current_ind in indication_names:
        ind_idx = indication_names.index(current_ind)
        features.append(ind_idx / max(num_indications - 1, 1))
    else:
        features.append(0.0)  # Stage 0: no active indication

    # 2. Number of indications (normalized)
    features.append(num_indications / 4.0)

    # 3. Current indication stage (normalized)
    current_ind_stage = ind_stages.get(current_ind, 0) if current_ind else 0
    features.append(current_ind_stage / 4.0)

    # 4. Fraction of indications explored (stage > 0)
    explored = sum(1 for s in ind_stages.values() if s > 0) if ind_stages else 0
    features.append(explored / max(num_indications, 1))

    # 5. Best indication stage (normalized)
    best_stage = max(ind_stages.values()) if ind_stages else 0
    features.append(best_stage / 4.0)

    # 6. Number of indication switches (normalized)
    # Count from gate history: how many pivot entries exist across indications
    n_switches = sum(
        1 for gh in state.program_tree.indication_gate_history.values()
        for d in gh.values() if d == "pivot"
    ) if state.program_tree.indication_gate_history else 0
    features.append(min(n_switches / 5.0, 1.0))

    # Pad or truncate to STATE_DIM
    if len(features) < STATE_DIM:
        features.extend([0.0] * (STATE_DIM - len(features)))
    else:
        features = features[:STATE_DIM]

    return np.array(features, dtype=np.float32)
