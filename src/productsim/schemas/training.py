"""Training data schemas and evaluation metrics."""

from __future__ import annotations

from pydantic import BaseModel, Field


class BCExample(BaseModel):
    """Behavior cloning training example (multi-head)."""

    state_features: list[float]
    action_index: int = Field(description="Template index (0-11)")
    gate_decision_index: int = Field(
        default=0, description="Gate decision: 0=go, 1=no_go, 2=pivot"
    )
    indication_target_index: int = Field(
        default=0, description="Target indication index (0-3): current for go/no_go, target for pivot"
    )
    stage_pivot_target: int = Field(
        default=1, ge=0, le=4,
        description="Target stage for pivot (1-4). 0 only at stage 0 (no indication).",
    )
    future_plan_length: int = Field(default=0, ge=0, le=3)
    policy_name: str
    trajectory_id: str
    step: int


class PreferencePair(BaseModel):
    """Pairwise preference for reward model training."""

    state_features: list[float]
    action_w_index: int = Field(description="Preferred (winner) action index")
    action_l_index: int = Field(description="Dispreferred (loser) action index")
    gate_w_index: int = Field(default=0, description="Winner gate: 0=none, 1=go, 2=no_go, 3=pivot")
    gate_l_index: int = Field(default=0, description="Loser gate: 0=none, 1=go, 2=no_go, 3=pivot")
    indication_w_index: int = Field(default=0, description="Winner indication target index (0-3)")
    indication_l_index: int = Field(default=0, description="Loser indication target index (0-3)")
    stage_pivot_w: int = Field(default=1, description="Winner stage pivot target (1-4)")
    stage_pivot_l: int = Field(default=1, description="Loser stage pivot target (1-4)")
    reward_w: float
    reward_l: float
    trajectory_id_w: str
    trajectory_id_l: str


class OfflineRLTransition(BaseModel):
    """Offline RL transition tuple (with auxiliary gate/plan labels)."""

    state_features: list[float]
    action_index: int
    reward: float
    next_state_features: list[float]
    done: bool
    trajectory_id: str
    step: int
    gate_decision_index: int = Field(
        default=0, description="Gate decision: 0=go, 1=no_go, 2=pivot"
    )
    indication_target_index: int = Field(
        default=0, description="Target indication index (0-3)"
    )
    stage_pivot_target: int = Field(
        default=1, ge=0, le=4,
        description="Target stage for pivot (1-4). 0 only at stage 0.",
    )
    future_plan_length: int = Field(default=0, ge=0, le=3)


class VerificationResult(BaseModel):
    """Result of verifying a single step."""

    step: int
    grounding_errors: list[dict[str, str]] = Field(default_factory=list)
    rule_violations: list[dict[str, str]] = Field(default_factory=list)
    is_valid: bool = True
    summary: str = "PASS"


class EvalMetrics(BaseModel):
    """Aggregate evaluation metrics for a policy (percentage-based)."""

    mean_reward: float
    std_reward: float
    pct_conversion_improvement: float = Field(
        description="Mean (final - start) / start for conversion_rate"
    )
    pct_churn_reduction: float = Field(
        description="Mean (start - final) / start for churn_rate"
    )
    mean_final_revenue: float = Field(
        default=0.0, description="Mean final quarterly revenue"
    )
    mean_final_market_size: float = Field(default=0.0, description="Mean final market size")
    pct_budget_used: float
    avg_steps: float
    avg_quarters_used: float = 0.0
    time_efficiency: float = Field(
        default=0.0, description="avg quarters_used / quarter_limit"
    )
    verification_pass_rate: float
    action_diversity: float
    gate_accuracy: float = Field(
        default=0.0, description="Fraction of correct gate decisions"
    )
    strategy_coherence: float = Field(
        default=0.0,
        description="Fraction of steps matching previously declared future plan",
    )
    mean_pop_benefit: float = Field(
        default=0.0, description="Mean final pop benefit (market * reach * conversion)"
    )
    mean_profit: float = Field(
        default=0.0, description="Mean final profit (cumulative_revenue - cumulative_cost)"
    )
    indication_pivot_rate: float = Field(
        default=0.0,
        description="Fraction of trajectories with at least one indication switch",
    )
    mean_indications_explored: float = Field(
        default=0.0,
        description="Mean number of indications explored (stage > 0) per trajectory",
    )
    mean_irl_reward: float = Field(
        default=0.0,
        description="Mean per-step IRL reward (from learned reward model, 0 if not computed)",
    )
