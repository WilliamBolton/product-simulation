"""Test schema serialization and validation."""

from __future__ import annotations

import json

from productsim.schemas import (
    Citation,
    Doc,
    Outcome,
    PlannedStep,
    ProductBrief,
    ProductHidden,
    ProgramEdge,
    ProgramNode,
    ProgramTree,
    StageGateDecision,
    State,
    StopCondition,
    StrategyAction,
    TextSpan,
    Transition,
    Trajectory,
)
from productsim.sim.product_generator import generate_product


def test_product_hidden_roundtrip():
    hidden, _ = generate_product(seed=0)
    dumped = hidden.model_dump_json()
    restored = ProductHidden.model_validate_json(dumped)
    assert restored.product_id == hidden.product_id
    assert restored.seed == hidden.seed
    assert restored.latent_churn_risk == hidden.latent_churn_risk
    assert restored.area in ("growth_saas", "mass_consumer", "sticky_enterprise", "viral_mobile", "regulated_fintech")


def test_product_brief_roundtrip():
    _, brief = generate_product(seed=0)
    dumped = brief.model_dump_json()
    restored = ProductBrief.model_validate_json(dumped)
    assert restored.product_id == brief.product_id
    assert restored.name == brief.name
    assert restored.category == brief.category
    assert 8 <= restored.quarter_limit <= 16


def test_doc_sha256_auto():
    doc = Doc(
        doc_id="test-doc",
        step=0,
        quarter=0,
        doc_type="dashboard",
        text="Hello world",
        created_at="2024-01-01T00:00:00Z",
    )
    assert len(doc.sha256) == 64  # valid hex sha256


def test_text_span_fields():
    span = TextSpan(start=0, end=5, text="Hello", span_type="metric", field_path="test")
    assert span.start == 0
    assert span.end == 5


def test_citation_fields():
    c = Citation(
        doc_id="d1", start_char=0, end_char=5,
        quoted_text="Hello", field_path="test", value_extracted="Hello",
    )
    assert c.doc_id == "d1"


def test_program_tree_roundtrip():
    tree = ProgramTree(
        product_id="p1",
        nodes=[ProgramNode(node_id="root", step=0, node_type="decision", template_id="")],
        edges=[],
        current_node_id="root",
        candidate_next_templates=["skip"],
        observed_path_node_ids=["root"],
    )
    dumped = tree.model_dump_json()
    restored = ProgramTree.model_validate_json(dumped)
    assert restored.product_id == "p1"
    assert len(restored.nodes) == 1
    assert restored.current_stage == 0


def test_state_roundtrip():
    _, brief = generate_product(seed=1)
    tree = ProgramTree(
        product_id=brief.product_id,
        nodes=[], edges=[],
        current_node_id="root",
        candidate_next_templates=[],
        observed_path_node_ids=[],
    )
    state = State(
        product_id=brief.product_id,
        step=0,
        current_quarter=0,
        brief=brief,
        program_tree=tree,
        current_kpis={"conversion_rate": 0.1, "churn_rate": 0.05, "revenue": 10000, "market_size": 50000},
        budget_remaining=100000,
    )
    dumped = state.model_dump_json()
    restored = State.model_validate_json(dumped)
    assert restored.step == 0
    assert restored.current_quarter == 0
    assert restored.current_kpis["conversion_rate"] == 0.1


def test_outcome_fields():
    o = Outcome(conversion_delta=0.01, churn_delta=-0.005, revenue_delta=0.02)
    assert o.uncertainty == 0.0
    assert o.flags == []


def test_strategy_action_roundtrip():
    action = StrategyAction(
        action_id="a1",
        current_step=PlannedStep(
            template_id="pilot_ab_test",
            rationale="Testing conversion",
        ),
        gate_decision=StageGateDecision(
            gate_id="gate_1", decision="go", rationale="KPIs look good",
        ),
        future_plan=[
            PlannedStep(template_id="full_ab_test", rationale="Scale up"),
        ],
        stop_conditions=[
            StopCondition(metric="churn_rate", operator=">", threshold=0.15, action_if_triggered="stop_program"),
        ],
        citations=[],
        parameters={},
    )
    dumped = action.model_dump_json()
    restored = StrategyAction.model_validate_json(dumped)
    assert restored.current_step.template_id == "pilot_ab_test"
    assert restored.gate_decision is not None
    assert restored.gate_decision.decision == "go"
    assert len(restored.future_plan) == 1
    assert len(restored.stop_conditions) == 1
    assert restored.stop_conditions[0].metric == "churn_rate"


def test_planned_step_conditions():
    ps = PlannedStep(
        template_id="full_ab_test",
        rationale="Scale if KPI met",
        conditions=["conversion_rate > 0.10", "quarter <= 6"],
    )
    assert len(ps.conditions) == 2


def test_transition_roundtrip():
    _, brief = generate_product(seed=2)
    tree = ProgramTree(product_id=brief.product_id, nodes=[], edges=[],
                       current_node_id="root", candidate_next_templates=[], observed_path_node_ids=[])
    kpis = {"conversion_rate": 0.1, "churn_rate": 0.05, "revenue": 10000, "market_size": 50000}
    state = State(product_id=brief.product_id, step=0, current_quarter=0, brief=brief,
                  program_tree=tree, current_kpis=kpis, budget_remaining=100000)
    action = StrategyAction(
        action_id="a1",
        current_step=PlannedStep(template_id="skip", rationale="wait"),
    )
    outcome = Outcome(conversion_delta=0.0, churn_delta=0.005, revenue_delta=-0.01)
    next_state = State(product_id=brief.product_id, step=1, current_quarter=1, brief=brief,
                       program_tree=tree, current_kpis=kpis, budget_remaining=100000)
    t = Transition(state=state, action=action, outcome=outcome,
                   next_state=next_state, reward=0.0, done=False)
    dumped = t.model_dump_json()
    restored = Transition.model_validate_json(dumped)
    assert restored.action.current_step.template_id == "skip"
