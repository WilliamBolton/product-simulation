"""Base policy interface returning StrategyAction."""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from random import Random

from productsim.schemas.evidence import Citation, Doc
from productsim.schemas.product import ProductHidden
from productsim.schemas.state import (
    PlannedStep,
    StageGateDecision,
    State,
    StopCondition,
    StrategyAction,
)


class BasePolicy(ABC):
    """Abstract base for all policies."""

    name: str = "base"

    @abstractmethod
    def select_action(
        self,
        state: State,
        docs: list[Doc],
        rng: Random,
        hidden: ProductHidden | None = None,
    ) -> StrategyAction:
        ...

    def _make_action_id(self) -> str:
        return str(uuid.uuid4())

    def _make_citations_from_dashboard(
        self,
        docs: list[Doc],
        fields: list[str] | None = None,
    ) -> list[Citation]:
        """Build citations from the dashboard doc's registered spans."""
        dashboard = next((d for d in docs if d.doc_type == "dashboard"), None)
        if dashboard is None:
            return []

        citations: list[Citation] = []
        target_fields = fields or ["conversion_delta", "churn_delta", "revenue_delta"]

        for span in dashboard.spans:
            if span.field_path in target_fields:
                citations.append(Citation(
                    doc_id=dashboard.doc_id,
                    start_char=span.start,
                    end_char=span.end,
                    quoted_text=span.text,
                    field_path=span.field_path,
                    value_extracted=span.text,
                ))

        return citations

    def _default_stop_conditions(self) -> list[StopCondition]:
        """Return sensible default stop conditions."""
        return [
            StopCondition(
                metric="churn_rate",
                operator=">",
                threshold=0.15,
                action_if_triggered="pivot_to_retention",
            ),
            StopCondition(
                metric="conversion_rate",
                operator="<",
                threshold=0.02,
                action_if_triggered="stop_program",
            ),
        ]
