"""Deterministic outcome model with area modifiers."""

from __future__ import annotations

from random import Random

from productsim.schemas.product import ProductHidden
from productsim.schemas.state import Outcome, State
from productsim.sim.action_registry import ActionTemplate

# Per-area churn ceilings (2x upper bounds from AREA_PARAMS).
# Reward is penalised when churn exceeds the ceiling for the product's area.
CHURN_CEILINGS: dict[str, float] = {
    "sticky_enterprise": 0.06,
    "regulated_fintech": 0.10,
    "growth_saas": 0.12,
    "mass_consumer": 0.24,
    "viral_mobile": 0.30,
}


def compute_outcome(
    state: State,
    template: ActionTemplate,
    hidden: ProductHidden,
    target_segment: str | None,
    step_rng: Random,
    *,
    indication_viability: float = 1.0,
) -> Outcome:
    """Compute the outcome of applying an action template.

    Incorporates area modifiers, diminishing returns,
    risk events, indication viability, and deterministic noise.
    """
    num_taken = len(state.actions_taken)
    diminishing = 1.0 / (1.0 + 0.15 * num_taken)

    # Area modifier
    area_mod = template.area_modifiers.get(hidden.area, 1.0)

    # Segment-weighted uplift
    if target_segment and target_segment in hidden.latent_uplift_by_segment:
        uplift = hidden.latent_uplift_by_segment[target_segment]
        responsiveness = hidden.segment_responsiveness.get(target_segment, 1.0)
    else:
        # Average across segments
        uplift = sum(hidden.latent_uplift_by_segment.values()) / max(
            len(hidden.latent_uplift_by_segment), 1
        )
        responsiveness = sum(hidden.segment_responsiveness.values()) / max(
            len(hidden.segment_responsiveness), 1
        )

    # Noise (deterministic given rng state)
    noise_cv = hidden.volatility * (step_rng.random() * 2 - 1) * 0.02
    noise_ch = hidden.volatility * (step_rng.random() * 2 - 1) * 0.01
    noise_rev = hidden.volatility * (step_rng.random() * 2 - 1) * 0.03

    # Risk realization
    risk_hit = step_rng.random() < template.risk

    # Raw deltas
    raw_cv = (
        template.conversion_effect * diminishing * area_mod
        * (1.0 + uplift) * responsiveness
    )
    raw_ch = template.churn_effect * diminishing * (1.0 + hidden.latent_churn_risk * 3)
    raw_rev = template.revenue_effect * diminishing * area_mod

    # Risk penalty: reverse half of positive effects
    if risk_hit:
        if raw_cv > 0:
            raw_cv *= -0.5
        if raw_ch < 0:
            raw_ch *= -0.5
        if raw_rev > 0:
            raw_rev *= -0.5

    # Indication viability multiplier: maps [0, 1] -> [0.2, 1.4]
    # Only dampens/amplifies positive effects; negatives pass through.
    ind_mult = 0.2 + 1.2 * indication_viability
    if raw_cv > 0:
        raw_cv *= ind_mult
    if raw_ch < 0:  # negative churn = good
        raw_ch *= ind_mult
    if raw_rev > 0:
        raw_rev *= ind_mult

    conversion_delta = round(raw_cv + noise_cv, 6)
    churn_delta = round(raw_ch + noise_ch, 6)

    # Revenue delta: action's marginal effect (used for evidence docs)
    cost_frac = template.cost
    competitor_drag = hidden.competitor_threat * 0.02
    revenue_delta = round(raw_rev - cost_frac * 0.5 - competitor_drag + noise_rev, 6)

    # Uncertainty estimate
    uncertainty = round(hidden.volatility * (1.0 + template.risk), 4)

    # Flags
    flags: list[str] = []
    if risk_hit:
        flags.append("risk_realized")
    if churn_delta > 0.02:
        flags.append("high_churn_increase")
    if conversion_delta > 0.05:
        flags.append("strong_conversion_gain")

    # Market size delta (population expansion/refinement)
    raw_market = template.market_effect * diminishing * area_mod
    if raw_market > 0:
        raw_market *= ind_mult
    market_delta = round(raw_market * (1.0 + noise_rev * 0.5), 6)

    return Outcome(
        conversion_delta=conversion_delta,
        churn_delta=churn_delta,
        revenue_delta=revenue_delta,
        market_delta=market_delta,
        uncertainty=uncertainty,
        flags=flags,
    )


def compute_reward(
    profit_delta: float,
    cumulative_pop_benefit_delta: float,
    profit_normalizer: float,
    pop_normalizer: float,
    *,
    churn_rate: float = 0.0,
    churn_ceiling: float = 1.0,
    churn_penalty_weight: float = 0.5,
) -> float:
    """Reward = normalized profit change + normalized pop_benefit change - churn penalty.

    The churn penalty activates when churn_rate exceeds the per-area ceiling,
    analogous to unacceptable side-effect levels in clinical trials.
    """
    norm_profit = profit_delta / max(profit_normalizer, 1.0)
    norm_pop = cumulative_pop_benefit_delta / max(pop_normalizer, 1.0)
    churn_penalty = churn_penalty_weight * max(0.0, (churn_rate - churn_ceiling) / churn_ceiling)
    return round(norm_profit + norm_pop - churn_penalty, 6)
