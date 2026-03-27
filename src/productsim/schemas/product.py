"""Product schemas: hidden latent params, visible brief, and area types."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

# --- Area types ---
# Each area type defines correlated latent parameter ranges.
# Clinical analogue mapping:
#   growth_saas       → Orphan drug (small pop, high signal)
#   mass_consumer     → Large population trial
#   sticky_enterprise → Chronic disease programme
#   viral_mobile      → Fast-recruiting trial
#   regulated_fintech → Regulatory-heavy programme

Area = Literal[
    "growth_saas",
    "mass_consumer",
    "sticky_enterprise",
    "viral_mobile",
    "regulated_fintech",
]

AREA_PARAMS: dict[str, dict[str, tuple[float, float]]] = {
    "growth_saas": {
        "base_conversion": (0.05, 0.12),
        "base_churn": (0.03, 0.06),
        "volatility": (0.10, 0.20),

        "competitor_threat": (0.1, 0.5),
    },
    "mass_consumer": {
        "base_conversion": (0.08, 0.20),
        "base_churn": (0.06, 0.12),
        "volatility": (0.15, 0.30),

        "competitor_threat": (0.3, 0.8),
    },
    "sticky_enterprise": {
        "base_conversion": (0.02, 0.06),
        "base_churn": (0.01, 0.03),
        "volatility": (0.05, 0.12),

        "competitor_threat": (0.05, 0.3),
    },
    "viral_mobile": {
        "base_conversion": (0.10, 0.25),
        "base_churn": (0.08, 0.15),
        "volatility": (0.20, 0.35),

        "competitor_threat": (0.4, 0.9),
    },
    "regulated_fintech": {
        "base_conversion": (0.03, 0.08),
        "base_churn": (0.02, 0.05),
        "volatility": (0.08, 0.15),

        "competitor_threat": (0.1, 0.4),
    },
}

# Map category to area type
CATEGORY_TO_AREA: dict[str, Area] = {
    "saas": "growth_saas",
    "ecommerce": "mass_consumer",
    "marketplace": "sticky_enterprise",
    "mobile_app": "viral_mobile",
    "fintech": "regulated_fintech",
}

Category = Literal["saas", "ecommerce", "mobile_app", "marketplace", "fintech"]


class ProductHidden(BaseModel):
    """Latent parameters NOT visible to the agent. Drive outcome model."""

    product_id: str
    seed: int
    area: Area
    viability: float = Field(ge=0.0, le=1.0, description="Programme viability: 0=unviable, 1=strong")
    market_size: int = Field(gt=0, description="Total addressable population / market units")
    base_price: float = Field(gt=0.0, description="Unit price or ARPU")
    exclusivity_quarters: int = Field(ge=4, le=12, description="Quarters of market exclusivity after stage 4")
    latent_uplift_by_segment: dict[str, float] = Field(
        description="Segment name -> latent conversion uplift factor"
    )
    latent_churn_risk: float = Field(ge=0.0, le=1.0)
    competitor_threat: float = Field(ge=0.0, le=1.0)
    segment_responsiveness: dict[str, float] = Field(
        description="Segment name -> responsiveness multiplier"
    )
    base_conversion: float = Field(ge=0.001, le=0.5)
    base_churn: float = Field(ge=0.005, le=0.3)
    volatility: float = Field(ge=0.0, le=0.5, description="Outcome noise scale")
    indication_viabilities: dict[str, float] = Field(
        default_factory=dict,
        description="indication_name -> viability (0.0-1.0). Hidden from agent.",
    )
    indication_templates: dict[str, list[str]] = Field(
        default_factory=dict,
        description="indication_name -> available template_ids. Hidden from agent.",
    )
    starting_indication: str = Field(default="", description="Default indication at episode start")


class ProductBrief(BaseModel):
    """Visible product information available to the agent."""

    product_id: str
    name: str
    category: Category
    target_users: str
    description: str
    num_segments: int = Field(ge=1, le=4)
    segment_names: list[str]
    budget_limit: float = Field(gt=0.0)
    quarter_limit: int = Field(ge=8, le=16, description="Episode deadline in quarters")
    scenario_difficulty: Literal["easy", "moderate", "hard"] = "moderate"
    estimated_market_size: int = Field(default=100_000, gt=0, description="Approximate market size (visible to agent)")
    area_name: str = Field(default="", description="Product area / therapeutic area analogue")
    scenario_description: str = Field(default="", description="Real-world analogue scenario")
    indication_names: list[str] = Field(
        default_factory=list,
        description="Available indications (visible to agent; viabilities hidden)",
    )
    num_indications: int = Field(default=1, ge=1, le=4)
