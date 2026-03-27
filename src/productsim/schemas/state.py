"""State, strategy action, outcome, and transition schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from productsim.schemas.evidence import Citation
from productsim.schemas.product import ProductBrief
from productsim.schemas.program import ProgramTree


class State(BaseModel):
    """Full observable state at a given step."""

    product_id: str
    step: int = Field(ge=0)
    current_quarter: int = Field(ge=0, default=0)
    brief: ProductBrief
    program_tree: ProgramTree
    docs_available: list[str] = Field(default_factory=list, description="doc_ids available")
    constraints: dict[str, Any] = Field(default_factory=dict)
    current_kpis: dict[str, float] = Field(
        description="conversion_rate, churn_rate, revenue, market_size"
    )
    budget_remaining: float
    actions_taken: list[str] = Field(
        default_factory=list, description="template_ids applied so far"
    )
    current_indication: str = Field(default="", description="Active indication name")


# --- Strategy Action (rich agent output) ---


class PlannedStep(BaseModel):
    """A single planned action with rationale and conditions."""

    template_id: str
    rationale: str = ""
    conditions: list[str] = Field(
        default_factory=list,
        description='e.g. ["conversion_rate > 0.10", "quarter <= 6"]',
    )


class StopCondition(BaseModel):
    """A condition under which the agent should halt or pivot."""

    metric: str
    operator: str = Field(description='Comparison operator: ">", "<", ">=", "<="')
    threshold: float
    action_if_triggered: str = Field(
        description='What to do: "stop_program", "pivot_to_retention", "skip"'
    )


class StageGateDecision(BaseModel):
    """An explicit go/no-go/pivot decision at a stage boundary."""

    gate_id: str
    decision: Literal["go", "no_go", "pivot"]
    rationale: str = ""
    citations: list[Citation] = Field(default_factory=list)
    pivot_target_stage: int | None = Field(
        default=None,
        description="Target stage for pivot (None = go back 1). Allows non-linear progression.",
    )
    pivot_target_indication: str | None = Field(
        default=None,
        description="Target indication for pivot (None = same indication, stage drops back).",
    )


class StrategyAction(BaseModel):
    """Rich structured agent output: current action + future plan + decisions."""

    action_id: str
    current_step: PlannedStep
    gate_decision: StageGateDecision | None = None
    future_plan: list[PlannedStep] = Field(default_factory=list)
    stop_conditions: list[StopCondition] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    parameters: dict[str, float] = Field(default_factory=dict)


class Outcome(BaseModel):
    """Ground-truth outcome from the simulator."""

    conversion_delta: float
    churn_delta: float
    revenue_delta: float
    market_delta: float = 0.0
    uncertainty: float = 0.0
    flags: list[str] = Field(default_factory=list)


class Transition(BaseModel):
    """A single step transition: (s, a, o, s', r, done)."""

    state: State
    action: StrategyAction
    outcome: Outcome
    next_state: State
    reward: float
    done: bool


class Trajectory(BaseModel):
    """A full episode of transitions plus metadata."""

    trajectory_id: str
    product_id: str
    policy_name: str
    seed: int
    transitions: list[Transition]
    total_reward: float
    final_kpis: dict[str, float]
    terminated_reason: str
    docs_store: dict[str, Any] = Field(
        default_factory=dict,
        description="doc_id -> Doc dict, for grounding verification",
    )
