"""LLM-based policy using OpenAI API for action selection."""

from __future__ import annotations

import json
import logging
import os
import time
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
from productsim.policies.base import BasePolicy
from productsim.sim.action_registry import TEMPLATE_REGISTRY

logger = logging.getLogger("productsim")


def build_strategy_prompt(state: State, docs: list[Doc]) -> str:
    """Build a strategy prompt from observable state and evidence docs.

    Shared between LLMPolicy and SFTPolicy.
    """
    available = state.program_tree.candidate_next_templates

    template_lines = []
    for tid in available:
        tmpl = TEMPLATE_REGISTRY.get(tid)
        if tmpl:
            template_lines.append(
                f"  - {tid}: {tmpl.description} "
                f"(cost: {tmpl.cost:.0%} of budget, duration: {tmpl.duration_quarters}Q, "
                f"stage: {tmpl.required_stage}+, risk: {tmpl.risk:.0%})"
            )

    doc_summaries = []
    for doc in docs[:5]:
        if doc is None:
            continue
        text = doc.text[:400] + "..." if len(doc.text) > 400 else doc.text
        doc_summaries.append(f"  [{doc.doc_type}] (doc_id: {doc.doc_id})\n  {text}")

    prompt = f"""You are an expert product strategist making sequential A/B testing decisions.

--- Product Brief ---
Name: {state.brief.name}
Category: {state.brief.category}
Target Users: {state.brief.target_users}
Description: {state.brief.description}
Area: {state.brief.area_name or 'N/A'}
Scenario: {state.brief.scenario_description or 'N/A'}
Difficulty: {state.brief.scenario_difficulty}
Estimated Market Size: {state.brief.estimated_market_size:,}
Segments: {', '.join(state.brief.segment_names)}
Budget Limit: ${state.brief.budget_limit:,.2f}
Quarter Limit: {state.brief.quarter_limit}

--- Current State ---
Step: {state.step}
Quarter: {state.current_quarter} / {state.brief.quarter_limit}
Stage: {state.program_tree.current_stage} (0=discovery, 1=prototype, 2=beta, 3=launch, 4=optimize)
Budget Remaining: ${state.budget_remaining:,.2f} ({state.budget_remaining / max(state.brief.budget_limit, 1):.0%})
Actions Taken So Far: {', '.join(state.actions_taken) if state.actions_taken else 'None'}

--- Current KPIs ---
Conversion Rate: {state.current_kpis.get('conversion_rate', 0):.4f}
Churn Rate: {state.current_kpis.get('churn_rate', 0):.4f}
Revenue: ${state.current_kpis.get('revenue', 0):,.2f}
Pop. Benefit: {state.current_kpis.get('pop_benefit', 0):,.0f}
Profit: ${state.current_kpis.get('profit', 0):,.2f}
Market Size: {state.current_kpis.get('market_size', 0):,.0f}

--- Available Action Templates ---
{chr(10).join(template_lines)}

--- Evidence Documents ---
{chr(10).join(doc_summaries) if doc_summaries else '  No documents available yet.'}

--- Indications ---
Active Indication: {state.current_indication or 'None (stage 0 is indication-independent)'}
Available Indications: {', '.join(state.brief.indication_names) if state.brief.indication_names else 'N/A'}
Indications Explored: {state.program_tree.indication_stages if state.program_tree.indication_stages else 'N/A'}
Stage 0 is preclinical — no indication is active. Use "go" with "pivot_target_indication" to enter an indication at stage 1.
At stages 1+, use "pivot" with "pivot_target_indication" to switch and "pivot_target_stage" (1-{max(1, state.program_tree.current_stage - 1)}) to choose the target stage.

--- Stage Gate Info ---
Current Stage: {state.program_tree.current_stage}
Gate History: {state.program_tree.gate_history}
You decide when to advance stages. Output a gate_decision with "go" to advance,
"no_go" to terminate the programme, or "pivot" to go back to an earlier stage (never stage 0).
At stage 0, use "go" with "pivot_target_indication" to enter a specific indication.
Base your decision on whether KPIs justify progression.

--- Instructions ---
Choose the best action template from the available options. Consider:
1. What action will most improve KPIs given the current state?
2. Should you make a stage gate decision (go/no_go/pivot) based on current KPIs?
3. What are your next 1-2 planned steps after this action?
4. What conditions should trigger stopping or pivoting?

Output valid JSON matching this schema:
{{
  "current_step": {{"template_id": "<available template ID>", "rationale": "<why this action>"}},
  "gate_decision": {{"gate_id": "gate_<stage>", "decision": "go|no_go|pivot", "rationale": "<why>", "pivot_target_indication": "<name or null>", "pivot_target_stage": <int or null>}} or null,
  "future_plan": [{{"template_id": "<id>", "rationale": "<why>", "conditions": ["<condition>"]}}],
  "stop_conditions": [{{"metric": "<kpi_name>", "operator": ">|<|>=|<=", "threshold": <float>, "action_if_triggered": "<what to do>"}}]
}}"""

    return prompt


class LLMPolicy(BasePolicy):
    """Policy that uses an OpenAI model to select actions via structured JSON output."""

    name = "llm"

    def __init__(
        self,
        model: str = "gpt-5.2",
        temperature: float = 0.3,
        api_key: str | None = None,
        max_retries: int = 3,
    ) -> None:
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError(
                "OpenAI package required. Install with: pip install 'productsim[llm]'"
            )

        self._client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
        self._model = model
        self._temperature = temperature
        self._max_retries = max_retries

    def select_action(
        self,
        state: State,
        docs: list[Doc],
        rng: Random,
        hidden: ProductHidden | None = None,
    ) -> StrategyAction:
        prompt = self._build_prompt(state, docs)
        raw = self._call_llm(prompt)
        return self._parse_response(raw, state, docs)

    def _build_prompt(self, state: State, docs: list[Doc]) -> str:
        """Build the full prompt from observable state and evidence docs."""
        return build_strategy_prompt(state, docs)

    def _call_llm(self, prompt: str) -> str:
        """Call the OpenAI API with retry logic."""
        for attempt in range(self._max_retries):
            try:
                response = self._client.chat.completions.create(
                    model=self._model,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are a product strategy expert. "
                                "Output valid JSON only, no markdown or explanation."
                            ),
                        },
                        {"role": "user", "content": prompt},
                    ],
                    temperature=self._temperature,
                    response_format={"type": "json_object"},
                    max_completion_tokens=1024,
                )
                return response.choices[0].message.content or "{}"
            except Exception as e:
                logger.warning(f"LLM call attempt {attempt + 1} failed: {e}")
                if attempt < self._max_retries - 1:
                    time.sleep(2 ** attempt)
                else:
                    logger.error(f"LLM call failed after {self._max_retries} attempts")
                    return "{}"

        return "{}"

    def _parse_response(
        self,
        raw: str,
        state: State,
        docs: list[Doc],
    ) -> StrategyAction:
        """Parse LLM JSON response into a StrategyAction."""
        available = set(state.program_tree.candidate_next_templates)

        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("LLM returned invalid JSON, falling back to skip")
            return self._fallback_action(state, docs)

        # --- Parse current_step ---
        current_step_data = data.get("current_step", {})
        template_id = current_step_data.get("template_id", "skip")
        if template_id not in available:
            logger.info(f"LLM chose unavailable template '{template_id}', falling back to skip")
            template_id = "skip"

        rationale = current_step_data.get("rationale", "LLM-selected action")

        current_step = PlannedStep(
            template_id=template_id,
            rationale=rationale,
        )

        # --- Parse gate_decision ---
        gate_decision = None
        gate_data = data.get("gate_decision")
        if gate_data and isinstance(gate_data, dict):
            decision = gate_data.get("decision", "go")
            if decision in ("go", "no_go", "pivot"):
                pivot_target_stage = gate_data.get("pivot_target_stage")
                if pivot_target_stage is not None:
                    try:
                        pivot_target_stage = max(1, int(pivot_target_stage))
                    except (ValueError, TypeError):
                        pivot_target_stage = None
                gate_decision = StageGateDecision(
                    gate_id=gate_data.get("gate_id", f"gate_{state.program_tree.current_stage}"),
                    decision=decision,
                    rationale=gate_data.get("rationale", ""),
                    pivot_target_indication=gate_data.get("pivot_target_indication"),
                    pivot_target_stage=pivot_target_stage,
                )

        # --- Parse future_plan ---
        future_plan = []
        for fp_data in data.get("future_plan", [])[:3]:
            if isinstance(fp_data, dict):
                fp_tid = fp_data.get("template_id", "skip")
                if fp_tid in TEMPLATE_REGISTRY:
                    future_plan.append(PlannedStep(
                        template_id=fp_tid,
                        rationale=fp_data.get("rationale", ""),
                        conditions=fp_data.get("conditions", []),
                    ))

        # --- Parse stop_conditions ---
        stop_conditions = []
        valid_metrics = {"conversion_rate", "churn_rate", "revenue", "market_size", "pop_benefit", "profit"}
        valid_operators = {">", "<", ">=", "<="}
        for sc_data in data.get("stop_conditions", [])[:3]:
            if isinstance(sc_data, dict):
                metric = sc_data.get("metric", "")
                operator = sc_data.get("operator", "")
                if metric in valid_metrics and operator in valid_operators:
                    try:
                        threshold = float(sc_data.get("threshold", 0))
                        stop_conditions.append(StopCondition(
                            metric=metric,
                            operator=operator,
                            threshold=threshold,
                            action_if_triggered=sc_data.get("action_if_triggered", "skip"),
                        ))
                    except (ValueError, TypeError):
                        pass

        if not stop_conditions:
            stop_conditions = self._default_stop_conditions()

        # --- Citations (use dashboard citations as fallback) ---
        citations = self._make_citations_from_dashboard(docs)

        return StrategyAction(
            action_id=self._make_action_id(),
            current_step=current_step,
            gate_decision=gate_decision,
            future_plan=future_plan,
            stop_conditions=stop_conditions,
            citations=citations,
            parameters={},
        )

    def _fallback_action(self, state: State, docs: list[Doc]) -> StrategyAction:
        """Return a safe skip action when LLM fails."""
        return StrategyAction(
            action_id=self._make_action_id(),
            current_step=PlannedStep(template_id="skip", rationale="LLM fallback"),
            stop_conditions=self._default_stop_conditions(),
            citations=self._make_citations_from_dashboard(docs),
        )
