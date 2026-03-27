"""Evidence document schemas: docs, text spans, and citations."""

from __future__ import annotations

import hashlib
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class TextSpan(BaseModel):
    """A character-offset range within an evidence document."""

    start: int = Field(ge=0)
    end: int = Field(ge=0)
    text: str
    span_type: Literal["metric", "delta", "segment", "action_name", "heading", "gate_condition"]
    field_path: str | None = Field(
        default=None, description="Semantic field, e.g. 'conversion_delta'"
    )


DocType = Literal[
    "dashboard",
    "exec_memo",
    "support_digest",
    "competitor_snippet",
    "stage_gate_report",
    "distractor",
]


class Doc(BaseModel):
    """A simulated evidence document with tracked text spans."""

    doc_id: str
    step: int = Field(ge=0)
    quarter: int = Field(ge=0, default=0)
    doc_type: DocType
    text: str
    source: str = "sim"
    created_at: str
    sha256: str = ""
    spans: list[TextSpan] = Field(default_factory=list)

    @model_validator(mode="after")
    def _compute_sha256(self) -> "Doc":
        if not self.sha256:
            self.sha256 = hashlib.sha256(self.text.encode()).hexdigest()
        return self


class Citation(BaseModel):
    """A reference from an action to a specific span in an evidence document."""

    doc_id: str
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)
    quoted_text: str
    field_path: str
    value_extracted: str
