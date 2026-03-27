"""Deterministic product generation from seeds with area-correlated params."""

from __future__ import annotations

import math
import uuid
from random import Random

from productsim.schemas.product import (
    AREA_PARAMS,
    CATEGORY_TO_AREA,
    ProductBrief,
    ProductHidden,
)

_PREFIXES = ["Cloud", "Data", "Smart", "Rapid", "Neo", "Open", "Next", "Prime", "Edge", "Flux"]
_CORES = ["Sync", "Flow", "Hub", "Pulse", "Core", "Wave", "Link", "Grid", "Beam", "Vault"]
_SUFFIXES = ["Pro", "Plus", "", "X", "One", "360", "Go", "Max"]

_CATEGORIES = ["saas", "ecommerce", "mobile_app", "marketplace", "fintech"]

_SEGMENT_POOL = ["enterprise", "consumer", "smb", "prosumer"]

# Templates always available for every indication (core set)
_CORE_TEMPLATES = [
    "compliance_audit", "discovery_research", "pilot_ab_test",
    "retention_intervention", "skip",
]

# Templates randomly assigned per indication (4-6 of these 7)
_OPTIONAL_TEMPLATES = [
    "competitive_response", "feature_deep_dive", "full_ab_test",
    "infrastructure_upgrade", "market_expansion", "pricing_experiment",
    "scaled_rollout",
]

_TARGET_USERS_BY_CATEGORY = {
    "saas": "B2B teams and enterprise organizations",
    "ecommerce": "Online shoppers and retail consumers",
    "mobile_app": "Mobile-first users across demographics",
    "marketplace": "Buyers and sellers in a two-sided market",
    "fintech": "Individuals and businesses managing finances",
}

_DESCRIPTIONS = [
    "A next-generation platform enabling seamless workflows and data-driven decisions.",
    "An innovative solution designed to optimize user engagement and growth metrics.",
    "A comprehensive tool for managing operations, analytics, and customer interactions.",
    "A modern platform built for scale, security, and superior user experience.",
    "A cutting-edge product leveraging automation to drive efficiency and revenue.",
]

# Market size ranges per area type
_MARKET_SIZE_RANGES: dict[str, tuple[int, int]] = {
    "growth_saas": (5_000, 50_000),
    "mass_consumer": (100_000, 2_000_000),
    "sticky_enterprise": (500, 5_000),
    "viral_mobile": (500_000, 10_000_000),
    "regulated_fintech": (10_000, 200_000),
}

# Price / ARPU ranges per area type
_PRICE_RANGES: dict[str, tuple[float, float]] = {
    "growth_saas": (50, 500),
    "mass_consumer": (5, 50),
    "sticky_enterprise": (1000, 10_000),
    "viral_mobile": (1, 20),
    "regulated_fintech": (20, 200),
}

# Product areas per category (clinical analogue: therapeutic area / indication)
_AREAS: dict[str, list[str]] = {
    "saas": [
        "Enterprise CRM adoption",
        "Developer tool rollout",
        "Team collaboration platform",
        "Cloud infrastructure migration",
        "Security compliance platform",
    ],
    "ecommerce": [
        "Seasonal product launch",
        "Cross-border expansion",
        "Loyalty program redesign",
        "Subscription box rollout",
        "Marketplace seller onboarding",
    ],
    "mobile_app": [
        "Social feature launch",
        "Gamification rollout",
        "Notification optimization",
        "In-app payment integration",
        "Content recommendation engine",
    ],
    "marketplace": [
        "Supply-side acquisition",
        "Trust & safety improvement",
        "Category expansion",
        "Pricing algorithm rollout",
        "Seller quality program",
    ],
    "fintech": [
        "Credit product launch",
        "Compliance automation",
        "Payment method expansion",
        "Risk scoring model rollout",
        "Digital banking feature",
    ],
}

# Scenario descriptions per category
_SCENARIOS: dict[str, list[str]] = {
    "saas": [
        "Niche workflow tool targeting a small but high-value enterprise segment",
        "Broad-spectrum productivity platform for mid-market adoption",
        "Developer-focused tooling with viral adoption potential",
        "Legacy system replacement requiring careful migration",
    ],
    "ecommerce": [
        "Mass-market consumer trial with high volume but thin margins",
        "Niche luxury segment test with low volume but high margins",
        "International expansion into an untested geographic market",
        "Subscription model pivot from one-time purchase",
    ],
    "mobile_app": [
        "Engagement feature for an established user base showing declining DAU",
        "New user acquisition feature targeting an adjacent demographic",
        "Monetization experiment balancing UX with revenue",
        "Platform feature enabling third-party integrations",
    ],
    "marketplace": [
        "Supply-constrained market requiring incentive-driven growth",
        "Demand-side expansion into a new vertical category",
        "Trust and quality initiative to reduce churn on both sides",
        "Algorithm-driven pricing to improve marketplace efficiency",
    ],
    "fintech": [
        "Regulatory-heavy product launch requiring phased compliance approvals",
        "Consumer credit product with complex risk-reward dynamics",
        "B2B payment solution for cross-border transactions",
        "Fraud prevention system requiring careful calibration",
    ],
}


def _uniform_in_range(rng: Random, low: float, high: float) -> float:
    """Draw a uniform random float in [low, high], rounded to 4 decimals."""
    return round(rng.uniform(low, high), 4)


def _generate_viability(rng: Random) -> float:
    """Generate viability score: ~20% unviable, ~60% moderate, ~20% strong."""
    roll = rng.random()
    if roll < 0.2:
        # Unviable: 0.0-0.3
        return round(rng.uniform(0.0, 0.3), 4)
    elif roll < 0.8:
        # Moderate: 0.3-0.7
        return round(rng.uniform(0.3, 0.7), 4)
    else:
        # Strong: 0.7-1.0
        return round(rng.uniform(0.7, 1.0), 4)


def _viability_to_difficulty(viability: float) -> str:
    """Map viability to coarse difficulty label visible to agent."""
    if viability >= 0.7:
        return "easy"
    elif viability >= 0.3:
        return "moderate"
    else:
        return "hard"


def generate_product(seed: int) -> tuple[ProductHidden, ProductBrief]:
    """Generate a product with hidden latent params and visible brief.

    Fully deterministic given the seed. Params are correlated via area type.
    """
    rng = Random(seed)
    product_id = str(uuid.UUID(int=rng.getrandbits(128), version=4))

    # Name
    name = f"{rng.choice(_PREFIXES)}{rng.choice(_CORES)} {rng.choice(_SUFFIXES)}".strip()

    # Category and area type
    category = rng.choice(_CATEGORIES)
    area_type = CATEGORY_TO_AREA[category]
    params = AREA_PARAMS[area_type]

    # Segments
    num_segments = rng.randint(1, 4)
    segment_names = rng.sample(_SEGMENT_POOL, k=num_segments)

    # Budget and episode length (quarter-based)
    budget_limit = round(rng.uniform(50_000, 500_000), 2)
    quarter_limit = rng.randint(8, 16)

    # Latent params — drawn from area-specific ranges
    base_conversion = _uniform_in_range(rng, *params["base_conversion"])
    base_churn = _uniform_in_range(rng, *params["base_churn"])
    volatility = _uniform_in_range(rng, *params["volatility"])
    competitor_threat = _uniform_in_range(rng, *params["competitor_threat"])

    # Segment-specific params (also area-influenced)
    latent_uplift = {s: round(rng.uniform(-0.02, 0.12), 4) for s in segment_names}
    latent_churn_risk = round(rng.uniform(base_churn * 0.5, base_churn * 2.0), 4)
    segment_resp = {s: round(rng.uniform(0.5, 2.0), 4) for s in segment_names}

    # Viability spectrum (Phase 2)
    viability = _generate_viability(rng)

    # Apply viability to base KPIs — low viability = worse starting conditions
    base_conversion = round(base_conversion * (0.3 + 0.7 * viability), 4)
    base_conversion = max(base_conversion, 0.001)  # enforce schema minimum
    base_churn = round(base_churn * (1.0 + 0.5 * (1.0 - viability)), 4)
    base_churn = min(base_churn, 0.3)  # enforce schema maximum

    # Market size and price
    mkt_lo, mkt_hi = _MARKET_SIZE_RANGES[area_type]
    market_size = rng.randint(mkt_lo, mkt_hi)
    price_lo, price_hi = _PRICE_RANGES[area_type]
    base_price = round(rng.uniform(price_lo, price_hi), 2)

    # Noisy market size estimate visible to agent
    estimated_market_size = max(1, int(market_size * rng.uniform(0.7, 1.3)))

    # Exclusivity quarters (Phase 4)
    exclusivity_quarters = rng.randint(4, 12)

    # Real-world analogues (Phase 5)
    area_name = rng.choice(_AREAS[category])
    scenario_description = rng.choice(_SCENARIOS[category])

    # Difficulty label from viability
    scenario_difficulty = _viability_to_difficulty(viability)

    # --- Indication branching ---
    # Number of indications: 10% get 1, 40% get 2, 35% get 3, 15% get 4
    ind_roll = rng.random()
    if ind_roll < 0.10:
        num_indications = 1
    elif ind_roll < 0.50:
        num_indications = 2
    elif ind_roll < 0.85:
        num_indications = 3
    else:
        num_indications = 4

    # Sample indication names from category-specific pool
    category_areas = _AREAS[category]
    if num_indications <= len(category_areas):
        indication_names = rng.sample(category_areas, k=num_indications)
    else:
        indication_names = list(category_areas[:num_indications])

    # Generate per-indication viability: ~40% low, ~30% moderate, ~30% high
    indication_viabilities: dict[str, float] = {}
    for ind_name in indication_names:
        v_roll = rng.random()
        if v_roll < 0.40:
            ind_viab = round(rng.uniform(0.05, 0.30), 4)
        elif v_roll < 0.70:
            ind_viab = round(rng.uniform(0.30, 0.60), 4)
        else:
            ind_viab = round(rng.uniform(0.60, 0.95), 4)
        indication_viabilities[ind_name] = ind_viab

    # Ensure at least one indication has viability >= 0.5
    if all(v < 0.5 for v in indication_viabilities.values()):
        best_ind = max(indication_viabilities, key=indication_viabilities.get)  # type: ignore[arg-type]
        indication_viabilities[best_ind] = round(rng.uniform(0.50, 0.85), 4)

    # Generate per-indication template subsets
    indication_templates: dict[str, list[str]] = {}
    for ind_name in indication_names:
        n_optional = rng.randint(4, 6)
        selected_optional = rng.sample(_OPTIONAL_TEMPLATES, k=n_optional)
        indication_templates[ind_name] = sorted(_CORE_TEMPLATES + selected_optional)

    starting_indication = indication_names[0]

    hidden = ProductHidden(
        product_id=product_id,
        seed=seed,
        area=area_type,
        viability=viability,
        market_size=market_size,
        base_price=base_price,
        exclusivity_quarters=exclusivity_quarters,
        latent_uplift_by_segment=latent_uplift,
        latent_churn_risk=latent_churn_risk,
        competitor_threat=competitor_threat,
        segment_responsiveness=segment_resp,
        base_conversion=base_conversion,
        base_churn=base_churn,
        volatility=volatility,
        indication_viabilities=indication_viabilities,
        indication_templates=indication_templates,
        starting_indication=starting_indication,
    )

    brief = ProductBrief(
        product_id=product_id,
        name=name,
        category=category,  # type: ignore[arg-type]
        target_users=_TARGET_USERS_BY_CATEGORY[category],
        description=rng.choice(_DESCRIPTIONS),
        num_segments=num_segments,
        segment_names=segment_names,
        budget_limit=budget_limit,
        quarter_limit=quarter_limit,
        scenario_difficulty=scenario_difficulty,
        estimated_market_size=estimated_market_size,
        area_name=area_name,
        scenario_description=scenario_description,
        indication_names=indication_names,
        num_indications=num_indications,
    )

    return hidden, brief


def generate_products(
    n: int, base_seed: int = 0
) -> list[tuple[ProductHidden, ProductBrief]]:
    """Generate n products with seeds base_seed .. base_seed+n-1."""
    return [generate_product(base_seed + i) for i in range(n)]
