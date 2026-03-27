"""Program tree schemas: nodes, edges, gate conditions, and the full tree."""

from __future__ import annotations

import operator
from typing import Literal

from pydantic import BaseModel, Field

# Supported gate condition operators
_OPS: dict[str, object] = {
    ">": operator.gt,
    "<": operator.lt,
    ">=": operator.ge,
    "<=": operator.le,
    "==": operator.eq,
}


def evaluate_gate_condition(condition: str, kpis: dict[str, float]) -> bool:
    """Evaluate a simple gate condition string against current KPIs.

    Condition format: ``"metric_name op threshold"``
    e.g. ``"conversion_rate > 0.05"``.

    Returns True if the condition is met (proceed/go), False otherwise.
    """
    parts = condition.strip().split()
    if len(parts) != 3:
        return False
    metric, op_str, threshold_str = parts
    if metric not in kpis or op_str not in _OPS:
        return False
    try:
        threshold = float(threshold_str)
    except ValueError:
        return False
    op_fn = _OPS[op_str]
    return bool(op_fn(kpis[metric], threshold))  # type: ignore[operator]


class ProgramNode(BaseModel):
    """A node in the program tree representing an experiment, update, or decision."""

    node_id: str
    step: int = Field(ge=0, description="Step at which this node was created/executed")
    quarter: int = Field(ge=0, default=0, description="Quarter in which this node was executed")
    node_type: Literal["experiment", "update", "decision", "stage_gate"]
    template_id: str
    parameters: dict[str, float] = Field(default_factory=dict)
    metrics: dict[str, float] | None = None
    stage: int = Field(ge=0, le=4, default=0)


class ProgramEdge(BaseModel):
    """An edge in the program tree representing a go/no-go or pivot decision."""

    edge_id: str
    from_node_id: str
    to_node_id: str
    decision_type: Literal["go", "no_go", "pivot"]
    condition: str | None = Field(
        default=None,
        description='Evaluable condition e.g. "conversion_rate > 0.05"',
    )
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)


class ProgramTree(BaseModel):
    """The full program tree tracking product development decisions."""

    product_id: str
    nodes: list[ProgramNode] = Field(default_factory=list)
    edges: list[ProgramEdge] = Field(default_factory=list)
    current_node_id: str = "root"
    current_stage: int = Field(ge=0, le=4, default=0)
    candidate_next_templates: list[str] = Field(
        default_factory=list,
        description="Available template_ids for next action",
    )
    observed_path_node_ids: list[str] = Field(
        default_factory=list,
        description="Only the node_ids that were actually executed",
    )
    gate_history: dict[int, str] = Field(
        default_factory=dict,
        description="stage -> gate decision (go/no_go/pivot)",
    )
    current_indication: str = Field(default="", description="Active indication name")
    indication_stages: dict[str, int] = Field(
        default_factory=dict,
        description="indication_name -> highest stage reached",
    )
    indication_gate_history: dict[str, dict[int, str]] = Field(
        default_factory=dict,
        description="indication_name -> {stage: decision}",
    )
