"""Registry of 12 action templates with area modifiers and rarity-gated availability."""

from __future__ import annotations

from enum import Enum
from random import Random
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from productsim.schemas.product import ProductHidden
    from productsim.schemas.state import State


class ActionCategory(str, Enum):
    RESEARCH = "research"
    TESTING = "testing"
    ROLLOUT = "rollout"
    PRICING = "pricing"
    RETENTION = "retention"
    INFRASTRUCTURE = "infrastructure"
    EXPANSION = "expansion"
    ANALYSIS = "analysis"
    COMPETITIVE = "competitive"
    COMPLIANCE = "compliance"
    SKIP = "skip"


class ActionTemplate(BaseModel):
    """Static definition of an experiment/action type.

    Clinical analogue documented per template.
    """

    template_id: str
    category: ActionCategory
    name: str
    description: str
    clinical_analogue: str = ""
    cost: float = Field(ge=0.0, le=1.0, description="Fraction of budget_limit")
    duration_quarters: int = Field(ge=1, le=4, default=1)
    required_stage: int = Field(ge=0, le=4, default=0)
    conversion_effect: float = 0.0
    churn_effect: float = 0.0
    revenue_effect: float = 0.0
    market_effect: float = 0.0
    risk: float = Field(ge=0.0, le=1.0, default=0.0)
    rarity: float = Field(ge=0.0, le=1.0, default=0.0)
    prerequisites: list[str] = Field(default_factory=list)
    incompatible_with: list[str] = Field(default_factory=list)
    area_modifiers: dict[str, float] = Field(
        default_factory=dict,
        description="area type -> effectiveness multiplier",
    )


# ---------------------------------------------------------------------------
# 12 templates
# ---------------------------------------------------------------------------

_TEMPLATES: list[ActionTemplate] = [
    ActionTemplate(
        template_id="discovery_research",
        category=ActionCategory.RESEARCH,
        name="User Research",
        description="Conduct user research to identify needs and opportunities",
        clinical_analogue="Preclinical study",
        cost=0.03, duration_quarters=1, required_stage=0,
        conversion_effect=0.02, churn_effect=-0.01, revenue_effect=0.01, market_effect=0.02,
        risk=0.05, rarity=0.0,
        area_modifiers={
            "growth_saas": 1.2, "mass_consumer": 0.9, "sticky_enterprise": 1.3,
            "viral_mobile": 0.8, "regulated_fintech": 1.1,
        },
    ),
    ActionTemplate(
        template_id="pilot_ab_test",
        category=ActionCategory.TESTING,
        name="Pilot A/B Test",
        description="Run a small-scale pilot A/B test on a targeted segment",
        clinical_analogue="Phase I trial",
        cost=0.05, duration_quarters=1, required_stage=0,
        conversion_effect=0.04, churn_effect=-0.01, revenue_effect=0.02, market_effect=0.01,
        risk=0.10, rarity=0.0,
        area_modifiers={
            "growth_saas": 1.1, "mass_consumer": 1.0, "sticky_enterprise": 0.9,
            "viral_mobile": 1.2, "regulated_fintech": 0.8,
        },
    ),
    ActionTemplate(
        template_id="full_ab_test",
        category=ActionCategory.TESTING,
        name="Full A/B Test",
        description="Run a full-scale A/B test across all segments",
        clinical_analogue="Phase II trial",
        cost=0.10, duration_quarters=2, required_stage=1,
        conversion_effect=0.06, churn_effect=-0.02, revenue_effect=0.04, market_effect=0.02,
        risk=0.15, rarity=0.1,
        prerequisites=["pilot_ab_test"],
        area_modifiers={
            "growth_saas": 1.0, "mass_consumer": 1.2, "sticky_enterprise": 0.8,
            "viral_mobile": 1.1, "regulated_fintech": 0.9,
        },
    ),
    ActionTemplate(
        template_id="scaled_rollout",
        category=ActionCategory.ROLLOUT,
        name="Scaled Rollout",
        description="Roll out a validated change to the full user base",
        clinical_analogue="Phase III trial",
        cost=0.15, duration_quarters=2, required_stage=2,
        conversion_effect=0.08, churn_effect=0.01, revenue_effect=0.08, market_effect=0.05,
        risk=0.20, rarity=0.2,
        prerequisites=["full_ab_test"],
        area_modifiers={
            "growth_saas": 1.0, "mass_consumer": 1.3, "sticky_enterprise": 0.7,
            "viral_mobile": 1.2, "regulated_fintech": 0.8,
        },
    ),
    ActionTemplate(
        template_id="pricing_experiment",
        category=ActionCategory.PRICING,
        name="Pricing Experiment",
        description="Test pricing changes to optimize revenue and conversion",
        clinical_analogue="Dose-finding study",
        cost=0.08, duration_quarters=1, required_stage=1,
        conversion_effect=0.03, churn_effect=0.01, revenue_effect=0.10, market_effect=0.01,
        risk=0.20, rarity=0.3,
        area_modifiers={
            "growth_saas": 1.3, "mass_consumer": 1.1, "sticky_enterprise": 0.9,
            "viral_mobile": 0.7, "regulated_fintech": 1.2,
        },
    ),
    ActionTemplate(
        template_id="retention_intervention",
        category=ActionCategory.RETENTION,
        name="Retention Program",
        description="Implement targeted retention interventions to reduce churn",
        clinical_analogue="Safety monitoring / adverse event management",
        cost=0.07, duration_quarters=1, required_stage=0,
        conversion_effect=0.01, churn_effect=-0.05, revenue_effect=0.03, market_effect=0.0,
        risk=0.08, rarity=0.1,
        area_modifiers={
            "growth_saas": 1.0, "mass_consumer": 1.2, "sticky_enterprise": 1.3,
            "viral_mobile": 1.1, "regulated_fintech": 0.9,
        },
    ),
    ActionTemplate(
        template_id="infrastructure_upgrade",
        category=ActionCategory.INFRASTRUCTURE,
        name="Platform Upgrade",
        description="Upgrade infrastructure for scalability and reliability",
        clinical_analogue="Manufacturing / CMC improvements",
        cost=0.12, duration_quarters=2, required_stage=1,
        conversion_effect=0.01, churn_effect=-0.03, revenue_effect=0.02, market_effect=0.0,
        risk=0.15, rarity=0.4,
        area_modifiers={
            "growth_saas": 1.2, "mass_consumer": 0.8, "sticky_enterprise": 1.4,
            "viral_mobile": 1.0, "regulated_fintech": 1.1,
        },
    ),
    ActionTemplate(
        template_id="market_expansion",
        category=ActionCategory.EXPANSION,
        name="Market Expansion",
        description="Expand into new markets or segments",
        clinical_analogue="Geographic expansion / new indication",
        cost=0.15, duration_quarters=2, required_stage=3,
        conversion_effect=0.05, churn_effect=0.02, revenue_effect=0.12, market_effect=0.10,
        risk=0.25, rarity=0.5,
        area_modifiers={
            "growth_saas": 0.9, "mass_consumer": 1.4, "sticky_enterprise": 0.6,
            "viral_mobile": 1.3, "regulated_fintech": 0.7,
        },
    ),
    ActionTemplate(
        template_id="feature_deep_dive",
        category=ActionCategory.ANALYSIS,
        name="Feature Analysis",
        description="Deep analysis of feature usage patterns and impact",
        clinical_analogue="Biomarker study",
        cost=0.04, duration_quarters=1, required_stage=0,
        conversion_effect=0.02, churn_effect=-0.01, revenue_effect=0.01, market_effect=0.01,
        risk=0.05, rarity=0.3,
        area_modifiers={
            "growth_saas": 1.1, "mass_consumer": 0.8, "sticky_enterprise": 1.2,
            "viral_mobile": 0.9, "regulated_fintech": 1.3,
        },
    ),
    ActionTemplate(
        template_id="competitive_response",
        category=ActionCategory.COMPETITIVE,
        name="Competitive Response",
        description="Strategic response to competitor moves",
        clinical_analogue="Competitor trial response / adaptive design",
        cost=0.10, duration_quarters=1, required_stage=1,
        conversion_effect=0.04, churn_effect=-0.02, revenue_effect=0.05, market_effect=0.02,
        risk=0.30, rarity=0.6,
        area_modifiers={
            "growth_saas": 0.8, "mass_consumer": 1.2, "sticky_enterprise": 0.7,
            "viral_mobile": 1.3, "regulated_fintech": 0.9,
        },
    ),
    ActionTemplate(
        template_id="compliance_audit",
        category=ActionCategory.COMPLIANCE,
        name="Compliance Audit",
        description="Conduct compliance audit and implement required changes",
        clinical_analogue="Regulatory filing / IND submission",
        cost=0.06, duration_quarters=1, required_stage=0,
        conversion_effect=-0.01, churn_effect=-0.01, revenue_effect=-0.02, market_effect=0.0,
        risk=0.05, rarity=0.5,
        area_modifiers={
            "growth_saas": 0.8, "mass_consumer": 0.7, "sticky_enterprise": 1.1,
            "viral_mobile": 0.6, "regulated_fintech": 1.5,
        },
    ),
    ActionTemplate(
        template_id="skip",
        category=ActionCategory.SKIP,
        name="No Action (Wait)",
        description="Do nothing this quarter; natural churn and market drift apply",
        clinical_analogue="Watchful waiting",
        cost=0.00, duration_quarters=1, required_stage=0,
        conversion_effect=0.00, churn_effect=0.005, revenue_effect=-0.01, market_effect=0.0,
        risk=0.00, rarity=0.0,
        area_modifiers={},
    ),
]

# Lookup by template_id
TEMPLATE_REGISTRY: dict[str, ActionTemplate] = {t.template_id: t for t in _TEMPLATES}

# Sorted list of all template IDs (canonical ordering for action indices)
ALL_TEMPLATE_IDS: list[str] = sorted(TEMPLATE_REGISTRY.keys())

NUM_ACTIONS: int = len(ALL_TEMPLATE_IDS)  # 12


def template_to_index(template_id: str) -> int:
    return ALL_TEMPLATE_IDS.index(template_id)


def index_to_template(index: int) -> str:
    return ALL_TEMPLATE_IDS[index]


def get_available_actions(
    state: State,
    hidden: ProductHidden,
    all_template_ids: list[str] | None = None,
) -> list[str]:
    """Return template_ids available at this step, applying rarity gate."""
    if all_template_ids is None:
        all_template_ids = ALL_TEMPLATE_IDS

    current_stage = state.program_tree.current_stage

    available: list[str] = []
    for tid in all_template_ids:
        tmpl = TEMPLATE_REGISTRY[tid]

        # Hard filters
        if tmpl.required_stage > current_stage:
            continue
        cost = tmpl.cost * state.brief.budget_limit
        if cost > state.budget_remaining:
            continue
        if any(p not in state.actions_taken for p in tmpl.prerequisites):
            continue
        if any(i in state.actions_taken for i in tmpl.incompatible_with):
            continue

        # Rarity gate: deterministic given (product_seed, step, template_id)
        if tmpl.rarity > 0.0:
            rarity_seed = hash((hidden.seed, state.step, tid)) & 0xFFFFFFFF
            rarity_rng = Random(rarity_seed)
            if rarity_rng.random() < tmpl.rarity:
                continue

        available.append(tid)

    # Always include skip
    if "skip" not in available:
        available.append("skip")

    return available
