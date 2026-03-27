"""Evidence document generator with character-offset tracking and stage gate reports."""

from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timezone
from random import Random

from productsim.schemas.evidence import Doc, TextSpan
from productsim.schemas.product import ProductBrief
from productsim.schemas.state import Outcome, State


class DocBuilder:
    """Builds document text while tracking character offsets for spans."""

    def __init__(self) -> None:
        self._parts: list[str] = []
        self._offset: int = 0
        self.spans: list[TextSpan] = []

    def add(
        self,
        text: str,
        span_type: str | None = None,
        field_path: str | None = None,
    ) -> TextSpan | None:
        start = self._offset
        self._parts.append(text)
        self._offset += len(text)
        if span_type is not None:
            span = TextSpan(
                start=start,
                end=self._offset,
                text=text,
                span_type=span_type,  # type: ignore[arg-type]
                field_path=field_path,
            )
            self.spans.append(span)
            return span
        return None

    def build(self) -> tuple[str, list[TextSpan]]:
        return "".join(self._parts), list(self.spans)


def _make_doc(
    doc_id: str,
    step: int,
    quarter: int,
    doc_type: str,
    builder: DocBuilder,
) -> Doc:
    text, spans = builder.build()
    return Doc(
        doc_id=doc_id,
        step=step,
        quarter=quarter,
        doc_type=doc_type,  # type: ignore[arg-type]
        text=text,
        source="sim",
        created_at=datetime.now(timezone.utc).isoformat(),
        sha256=hashlib.sha256(text.encode()).hexdigest(),
        spans=spans,
    )


def _build_dashboard(
    state: State,
    outcome: Outcome,
    step: int,
    quarter: int,
    brief: ProductBrief,
) -> Doc:
    """Authoritative dashboard with all numeric KPIs and deltas."""
    b = DocBuilder()
    doc_id = str(uuid.uuid4())

    b.add("=== Dashboard Summary: Q", "heading")
    b.add(str(quarter), "metric", "quarter")
    b.add(f" (Step {step}) ===\n\n")

    b.add(f"Product: {brief.name} ({brief.product_id})\n")
    b.add(f"Category: {brief.category}\n")
    b.add(f"Quarter: {quarter} / {brief.quarter_limit}\n\n")

    b.add("--- Current Metrics ---\n", "heading")

    cv = state.current_kpis["conversion_rate"]
    b.add("Conversion Rate: ")
    b.add(f"{cv:.4f}", "metric", "conversion_rate")
    b.add("\n")

    ch = state.current_kpis["churn_rate"]
    b.add("Churn Rate: ")
    b.add(f"{ch:.4f}", "metric", "churn_rate")
    b.add("\n")

    rev = state.current_kpis["revenue"]
    b.add("Monthly Revenue: $")
    b.add(f"{rev:,.2f}", "metric", "revenue")
    b.add("\n")

    pop = state.current_kpis.get("pop_benefit", 0)
    b.add("Pop. Benefit: ")
    b.add(f"{pop:,.0f}", "metric", "pop_benefit")
    b.add("\n")

    mkt = state.current_kpis.get("market_size", 0)
    b.add("Market Size: ")
    b.add(f"{mkt:,.0f}", "metric", "market_size")
    b.add("\n")

    profit = state.current_kpis.get("profit", 0)
    b.add("Profit: $")
    b.add(f"{profit:,.2f}", "metric", "profit")
    b.add("\n")

    b.add("Budget Remaining: $")
    b.add(f"{state.budget_remaining:,.2f}", "metric", "budget_remaining")
    b.add("\n")

    b.add(f"Estimated Market Size: {brief.estimated_market_size:,}\n")
    b.add(f"Stage: {state.program_tree.current_stage}\n\n")

    # Indication info
    if state.current_indication:
        b.add(f"Active Indication: {state.current_indication}\n")
    if state.brief.indication_names:
        b.add(f"Available Indications: {', '.join(state.brief.indication_names)}\n")
    b.add("\n")

    b.add("--- Observed Deltas ---\n", "heading")

    b.add("Conversion Delta: ")
    b.add(f"{outcome.conversion_delta:+.4f}", "delta", "conversion_delta")
    b.add("\n")

    b.add("Churn Delta: ")
    b.add(f"{outcome.churn_delta:+.4f}", "delta", "churn_delta")
    b.add("\n")

    b.add("Revenue Delta: ")
    b.add(f"{outcome.revenue_delta:+.4f}", "delta", "revenue_delta")
    b.add("\n")

    return _make_doc(doc_id, step, quarter, "dashboard", b)


def _build_exec_memo(
    state: State,
    outcome: Outcome,
    step: int,
    quarter: int,
    brief: ProductBrief,
    template_name: str,
    rng: Random,
) -> Doc:
    """Executive memo with numbers + rationale text."""
    b = DocBuilder()
    doc_id = str(uuid.uuid4())

    b.add(f"EXECUTIVE MEMO — Q{quarter} ", "heading")
    b.add(f"(Step {step})")
    b.add("\n\n")

    b.add(f"Re: {brief.name} experiment update\n\n")

    quarters_remaining = brief.quarter_limit - quarter
    b.add(f"Timeline: {quarters_remaining} quarters remaining until deadline.\n\n")

    b.add(f"We executed '{template_name}' this period. ")

    if outcome.conversion_delta > 0:
        b.add("Conversion improved by ")
        b.add(f"{outcome.conversion_delta:+.4f}", "delta", "conversion_delta")
        b.add(", indicating positive user response. ")
    else:
        b.add("Conversion shifted by ")
        b.add(f"{outcome.conversion_delta:+.4f}", "delta", "conversion_delta")
        b.add(". ")

    b.add("Churn moved ")
    b.add(f"{outcome.churn_delta:+.4f}", "delta", "churn_delta")

    if outcome.churn_delta > 0.01:
        b.add(" — this warrants attention. ")
    else:
        b.add(". ")

    b.add("Revenue impact: ")
    b.add(f"{outcome.revenue_delta:+.4f}", "delta", "revenue_delta")
    b.add(".\n\n")

    # Indication pivot hint when outcomes are poor
    if outcome.conversion_delta < 0.01 and state.brief.num_indications > 1:
        b.add("Note: Results have been underwhelming. Consider alternative indications ")
        b.add(f"({state.brief.num_indications - 1} available).\n\n")

    rationales = [
        "The team recommends monitoring these trends closely over the next cycle.",
        "We suggest continuing investment in this area based on early signals.",
        "Further analysis is needed to understand the segment-level effects.",
        "Market conditions remain favorable for continued experimentation.",
    ]
    b.add(rng.choice(rationales))
    b.add("\n")

    return _make_doc(doc_id, step, quarter, "exec_memo", b)


def _build_support_digest(
    state: State,
    outcome: Outcome,
    step: int,
    quarter: int,
    rng: Random,
) -> Doc:
    """Support digest with qualitative language + churn hints."""
    b = DocBuilder()
    doc_id = str(uuid.uuid4())

    b.add(f"SUPPORT DIGEST — Q{quarter} ", "heading")
    b.add(f"(Step {step})")
    b.add("\n\n")

    churn_rate = state.current_kpis["churn_rate"]
    if churn_rate > 0.08:
        b.add("Support ticket volume has increased notably. ")
        b.add("Several users report dissatisfaction with recent changes. ")
        b.add("Current churn rate: ")
        b.add(f"{churn_rate:.4f}", "metric", "churn_rate")
        b.add("\n")
    else:
        b.add("Support ticket volume remains stable. ")
        b.add("User sentiment is generally positive. ")
        b.add("Churn rate: ")
        b.add(f"{churn_rate:.4f}", "metric", "churn_rate")
        b.add("\n")

    b.add("\n")

    observations = [
        "Users in the enterprise segment have requested more granular controls.",
        "Mobile users report improved loading times after recent updates.",
        "Several feature requests align with the current product roadmap.",
        "Competitor activity has increased in our core market segment.",
        "New user activation rates show promising early indicators.",
    ]
    for obs in rng.sample(observations, k=min(2, len(observations))):
        b.add(f"- {obs}\n")

    return _make_doc(doc_id, step, quarter, "support_digest", b)


def _build_competitor_snippet(
    state: State,
    outcome: Outcome,
    step: int,
    quarter: int,
    competitor_threat: float,
    rng: Random,
) -> Doc:
    """Market/competitor context snippet."""
    b = DocBuilder()
    doc_id = str(uuid.uuid4())

    b.add(f"COMPETITOR INTELLIGENCE — Q{quarter} ", "heading")
    b.add(f"(Step {step})")
    b.add("\n\n")

    if competitor_threat > 0.6:
        b.add("HIGH ALERT: Competitor has launched a directly competing feature. ")
        b.add("Market pressure is significant. ")
    elif competitor_threat > 0.3:
        b.add("MODERATE: Competitor activity in adjacent markets noted. ")
    else:
        b.add("LOW: No significant competitor moves detected this period. ")

    b.add("Threat level: ")
    b.add(f"{competitor_threat:.2f}", "metric", "competitor_threat")
    b.add("\n\n")

    snippets = [
        "Industry reports suggest consolidation in the market.",
        "A new entrant has raised significant funding in our space.",
        "Regulatory changes may affect pricing strategies industry-wide.",
        "Customer acquisition costs are rising across the sector.",
    ]
    b.add(rng.choice(snippets))
    b.add("\n")

    return _make_doc(doc_id, step, quarter, "competitor_snippet", b)


def _build_stage_gate_report(
    state: State,
    step: int,
    quarter: int,
    brief: ProductBrief,
    rng: Random,
) -> Doc:
    """Stage gate report: KPI summary at stage boundary for policy to evaluate."""
    b = DocBuilder()
    doc_id = str(uuid.uuid4())

    stage = state.program_tree.current_stage
    b.add(f"STAGE GATE REPORT — Stage {stage} Review, Q{quarter}\n\n", "heading")

    b.add(f"Product: {brief.name}\n")
    b.add(f"Quarters remaining: {brief.quarter_limit - quarter}\n\n")

    b.add("--- Current KPIs ---\n", "heading")
    for metric in ["conversion_rate", "churn_rate", "revenue", "market_size", "pop_benefit", "profit"]:
        val = state.current_kpis.get(metric, 0.0)
        b.add(f"  {metric}: ")
        if metric in ("revenue", "profit"):
            fmt = f"${val:,.2f}"
        elif metric in ("pop_benefit", "market_size"):
            fmt = f"{val:,.0f}"
        else:
            fmt = f"{val:.4f}"
        b.add(fmt, "metric", metric)
        b.add("\n")

    b.add("\n")

    # Per-indication stage progress
    if state.program_tree.indication_stages:
        b.add("--- Per-Indication Progress ---\n", "heading")
        for ind_name, ind_stage in state.program_tree.indication_stages.items():
            marker = " (active)" if ind_name == state.program_tree.current_indication else ""
            b.add(f"  {ind_name}: Stage {ind_stage}{marker}\n")
        b.add("\n")

    recommendations = [
        "The data suggests proceeding may be warranted, though risks remain.",
        "Results are mixed — further analysis before committing is advisable.",
        "Early indicators are positive but the team has concerns about sustainability.",
        "The evidence supports a cautious approach with conditional progression.",
        "Strong signals in some segments offset weaker performance in others.",
    ]
    b.add("Recommendation: ")
    b.add(rng.choice(recommendations))
    b.add("\n")

    return _make_doc(doc_id, step, quarter, "stage_gate_report", b)


def _build_distractor(step: int, quarter: int, rng: Random) -> Doc:
    """Distractor doc with irrelevant numbers from a different context."""
    b = DocBuilder()
    doc_id = str(uuid.uuid4())

    b.add("INTERNAL REPORT — Other Division\n\n", "heading")
    b.add("The following metrics pertain to a separate product line:\n")
    b.add("Conversion Rate: ")
    b.add(f"{rng.uniform(0.01, 0.30):.4f}", "metric", "other_conversion")
    b.add("\n")
    b.add("Churn Rate: ")
    b.add(f"{rng.uniform(0.01, 0.15):.4f}", "metric", "other_churn")
    b.add("\n")
    b.add("Revenue: $")
    b.add(f"{rng.uniform(1000, 50000):,.2f}", "metric", "other_revenue")
    b.add("\nNote: These figures are NOT related to the current product.\n")

    return _make_doc(doc_id, step, quarter, "distractor", b)



def generate_evidence_docs(
    state: State,
    outcome: Outcome,
    brief: ProductBrief,
    template_name: str,
    competitor_threat: float,
    step: int,
    quarter: int,
    rng: Random,
    at_stage_boundary: bool = False,
) -> list[Doc]:
    """Generate 2-5 evidence documents for a single step.

    Always includes dashboard (ground truth). Other docs add
    overlapping information with varying levels of detail.
    At stage boundaries, includes a stage gate report.
    """
    docs: list[Doc] = []

    # Always: dashboard (authoritative)
    docs.append(_build_dashboard(state, outcome, step, quarter, brief))

    # Always: exec memo
    docs.append(_build_exec_memo(state, outcome, step, quarter, brief, template_name, rng))

    # 70% chance: support digest
    if rng.random() < 0.7:
        docs.append(_build_support_digest(state, outcome, step, quarter, rng))

    # 50% chance: competitor snippet
    if rng.random() < 0.5:
        docs.append(
            _build_competitor_snippet(state, outcome, step, quarter, competitor_threat, rng)
        )

    # Stage gate report at boundaries
    if at_stage_boundary:
        docs.append(_build_stage_gate_report(state, step, quarter, brief, rng))

    # 20% chance: distractor
    if rng.random() < 0.2:
        docs.append(_build_distractor(step, quarter, rng))

    return docs
