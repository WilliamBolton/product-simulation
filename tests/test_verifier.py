"""Test verifier: grounding + rule checks."""

from __future__ import annotations

from productsim.schemas.evidence import Citation, Doc, TextSpan
from productsim.schemas.state import PlannedStep, State, StrategyAction
from productsim.schemas.program import ProgramTree
from productsim.sim.product_generator import generate_product
from productsim.sim.program_graph import build_program_tree
from productsim.verifier import check_grounding, check_rules, verify_step


def _make_doc_with_span() -> Doc:
    """Create a test doc with a known span."""
    return Doc(
        doc_id="doc-1",
        step=0,
        quarter=0,
        doc_type="dashboard",
        text="Conversion Delta: +0.0300",
        created_at="2024-01-01T00:00:00Z",
        spans=[
            TextSpan(
                start=18, end=25, text="+0.0300",
                span_type="delta", field_path="conversion_delta",
            ),
        ],
    )


def _make_action(template_id: str = "skip", citations: list[Citation] | None = None) -> StrategyAction:
    return StrategyAction(
        action_id="a1",
        current_step=PlannedStep(template_id=template_id, rationale="test"),
        citations=citations or [],
    )


def test_grounding_valid_citation():
    doc = _make_doc_with_span()
    action = _make_action(
        citations=[
            Citation(
                doc_id="doc-1", start_char=18, end_char=25,
                quoted_text="+0.0300", field_path="conversion_delta",
                value_extracted="+0.0300",
            ),
        ],
    )
    errors = check_grounding(action, {"doc-1": doc})
    assert len(errors) == 0


def test_grounding_wrong_text():
    doc = _make_doc_with_span()
    action = _make_action(
        citations=[
            Citation(
                doc_id="doc-1", start_char=18, end_char=25,
                quoted_text="WRONG!!", field_path="conversion_delta",
                value_extracted="WRONG",
            ),
        ],
    )
    errors = check_grounding(action, {"doc-1": doc})
    assert len(errors) == 1
    assert errors[0]["type"] == "text_mismatch"


def test_grounding_out_of_range():
    doc = _make_doc_with_span()
    action = _make_action(
        citations=[
            Citation(
                doc_id="doc-1", start_char=0, end_char=999,
                quoted_text="too long", field_path="test",
                value_extracted="",
            ),
        ],
    )
    errors = check_grounding(action, {"doc-1": doc})
    assert len(errors) == 1
    assert errors[0]["type"] == "offset_out_of_range"


def test_grounding_doc_not_found():
    action = _make_action(
        citations=[
            Citation(
                doc_id="nonexistent", start_char=0, end_char=5,
                quoted_text="hello", field_path="test",
                value_extracted="hello",
            ),
        ],
    )
    errors = check_grounding(action, {})
    assert len(errors) == 1
    assert errors[0]["type"] == "doc_not_found"


def test_rule_no_citations():
    _, brief = generate_product(seed=60)
    tree = build_program_tree(brief, seed=60)
    state = State(
        product_id=brief.product_id, step=0, current_quarter=0, brief=brief,
        program_tree=tree,
        current_kpis={"conversion_rate": 0.1, "churn_rate": 0.05, "revenue": 50000, "market_size": 50000},
        budget_remaining=brief.budget_limit,
    )
    action = _make_action("skip")
    violations = check_rules(state, action)
    rule_names = [v["rule"] for v in violations]
    assert "no_citations" in rule_names


def test_verify_step_combined():
    _, brief = generate_product(seed=61)
    tree = build_program_tree(brief, seed=61)
    state = State(
        product_id=brief.product_id, step=0, current_quarter=0, brief=brief,
        program_tree=tree,
        current_kpis={"conversion_rate": 0.1, "churn_rate": 0.05, "revenue": 50000, "market_size": 50000},
        budget_remaining=brief.budget_limit,
    )
    action = _make_action("skip")
    result = verify_step(state, action, {})
    # Should fail because no citations
    assert not result.is_valid
    assert "FAIL" in result.summary
