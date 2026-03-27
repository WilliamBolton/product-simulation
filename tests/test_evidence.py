"""Test evidence document generation and char-offset correctness."""

from __future__ import annotations

from random import Random

from productsim.schemas.state import Outcome, State
from productsim.sim.evidence_generator import DocBuilder, generate_evidence_docs
from productsim.sim.product_generator import generate_product
from productsim.sim.program_graph import build_program_tree


def test_doc_builder_offsets():
    """DocBuilder tracks correct character offsets."""
    b = DocBuilder()
    b.add("Hello ")
    span = b.add("0.1234", span_type="metric", field_path="test")
    b.add(" world")
    text, spans = b.build()

    assert text == "Hello 0.1234 world"
    assert span is not None
    assert span.start == 6
    assert span.end == 12
    assert span.text == "0.1234"
    assert text[span.start:span.end] == span.text


def test_doc_builder_multiple_spans():
    """Multiple spans have non-overlapping correct offsets."""
    b = DocBuilder()
    s1 = b.add("AAA", span_type="metric", field_path="a")
    b.add(" | ")
    s2 = b.add("BBB", span_type="delta", field_path="b")
    text, spans = b.build()

    assert len(spans) == 2
    assert text[s1.start:s1.end] == "AAA"
    assert text[s2.start:s2.end] == "BBB"
    assert s1.end <= s2.start  # non-overlapping


def test_generated_doc_spans_match_text():
    """All spans in generated evidence docs match their text positions."""
    hidden, brief = generate_product(seed=50)
    tree = build_program_tree(brief, hidden.seed)

    state = State(
        product_id=brief.product_id,
        step=1,
        current_quarter=1,
        brief=brief,
        program_tree=tree,
        current_kpis={"conversion_rate": 0.10, "churn_rate": 0.05, "revenue": 50000, "market_size": 50000},
        budget_remaining=200000,
        actions_taken=[],
    )

    outcome = Outcome(
        conversion_delta=0.03,
        churn_delta=-0.01,
        revenue_delta=0.05,
    )

    docs = generate_evidence_docs(
        state=state,
        outcome=outcome,
        brief=brief,
        template_name="Test Action",
        competitor_threat=0.5,
        step=1,
        quarter=1,
        rng=Random(50),
    )

    assert len(docs) >= 2  # at least dashboard + exec memo

    for doc in docs:
        for span in doc.spans:
            actual = doc.text[span.start:span.end]
            assert actual == span.text, (
                f"Span mismatch in {doc.doc_type}: "
                f"expected '{span.text}' at [{span.start}:{span.end}], got '{actual}'"
            )


def test_dashboard_has_delta_spans():
    """Dashboard doc should contain conversion_delta, churn_delta, revenue_delta spans."""
    hidden, brief = generate_product(seed=51)
    tree = build_program_tree(brief, hidden.seed)

    state = State(
        product_id=brief.product_id,
        step=1,
        current_quarter=1,
        brief=brief,
        program_tree=tree,
        current_kpis={"conversion_rate": 0.10, "churn_rate": 0.05, "revenue": 50000, "market_size": 50000},
        budget_remaining=200000,
        actions_taken=[],
    )

    outcome = Outcome(conversion_delta=0.03, churn_delta=-0.01, revenue_delta=0.05)

    docs = generate_evidence_docs(
        state=state, outcome=outcome, brief=brief,
        template_name="Test", competitor_threat=0.3, step=1, quarter=1, rng=Random(51),
    )

    dashboard = next(d for d in docs if d.doc_type == "dashboard")
    field_paths = {s.field_path for s in dashboard.spans if s.field_path}

    assert "conversion_delta" in field_paths
    assert "churn_delta" in field_paths
    assert "revenue_delta" in field_paths


def test_stage_gate_report_generated():
    """Stage gate report should be generated when at_stage_boundary=True."""
    hidden, brief = generate_product(seed=52)
    tree = build_program_tree(brief, hidden.seed)

    state = State(
        product_id=brief.product_id,
        step=3,
        current_quarter=4,
        brief=brief,
        program_tree=tree,
        current_kpis={"conversion_rate": 0.10, "churn_rate": 0.05, "revenue": 50000, "market_size": 50000},
        budget_remaining=200000,
        actions_taken=["discovery_research", "pilot_ab_test"],
    )

    outcome = Outcome(conversion_delta=0.02, churn_delta=-0.005, revenue_delta=0.03)

    docs = generate_evidence_docs(
        state=state, outcome=outcome, brief=brief,
        template_name="Full A/B Test", competitor_threat=0.3,
        step=3, quarter=4, rng=Random(52),
        at_stage_boundary=True,
    )

    doc_types = {d.doc_type for d in docs}
    assert "stage_gate_report" in doc_types
