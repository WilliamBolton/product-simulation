"""Simulation environment: reset/step/is_done loop with quarter-based time."""

from __future__ import annotations

from random import Random

from productsim.schemas.evidence import Doc
from productsim.schemas.product import ProductBrief, ProductHidden
from productsim.schemas.program import ProgramNode, ProgramTree
from productsim.schemas.state import Outcome, State, StrategyAction, Transition
from productsim.sim.action_registry import (
    TEMPLATE_REGISTRY,
    get_available_actions,
)
from productsim.sim.evidence_generator import generate_evidence_docs
from productsim.sim.outcome_model import CHURN_CEILINGS, compute_outcome, compute_reward
from productsim.sim.program_graph import build_program_tree


class Environment:
    """Sequential decision environment for product experiments with quarter-based time."""

    # Population reach factor by stage (fraction of market accessible)
    _STAGE_REACH = {0: 0.0, 1: 0.01, 2: 0.05, 3: 0.2, 4: 1.0}

    def __init__(self) -> None:
        self.hidden: ProductHidden | None = None
        self.brief: ProductBrief | None = None
        self.tree: ProgramTree | None = None
        self.rng: Random = Random(0)
        self._docs_store: dict[str, Doc] = {}
        self._no_go_issued: bool = False
        self._quarters_at_stage4: int = 0
        self._current_indication: str = ""
        self._indication_stages: dict[str, int] = {}
        self._indication_gate_history: dict[str, dict[int, str]] = {}
        self._indication_switches: int = 0

    def reset(
        self,
        hidden: ProductHidden,
        brief: ProductBrief,
        seed: int | None = None,
    ) -> State:
        """Initialize a new episode for a product."""
        self.hidden = hidden
        self.brief = brief
        self.rng = Random(seed if seed is not None else hidden.seed)
        self.tree = build_program_tree(brief, hidden.seed)
        self._docs_store = {}
        self._no_go_issued = False
        self._quarters_at_stage4 = 0

        # Indication tracking — stage 0 is indication-independent (preclinical)
        self._current_indication = ""  # No indication at stage 0
        self._indication_stages = {name: 0 for name in hidden.indication_viabilities}
        self._indication_gate_history = {name: {} for name in hidden.indication_viabilities}
        self._indication_switches = 0

        kpis = {
            "conversion_rate": hidden.base_conversion,
            "churn_rate": hidden.base_churn,
            "revenue": 0.0,  # No revenue during discovery (stage_reach[0] = 0.0)
            "market_size": float(self.hidden.market_size),
            "pop_benefit": 0.0,  # market_size * stage_reach * conversion
            "cumulative_revenue": 0.0,
            "cumulative_cost": 0.0,
            "profit": 0.0,
            "cumulative_pop_benefit": 0.0,
        }

        # Stage 0: all templates available (no indication filtering)
        # Set indication info on the tree
        self.tree.current_indication = ""
        self.tree.indication_stages = dict(self._indication_stages)
        self.tree.indication_gate_history = {k: dict(v) for k, v in self._indication_gate_history.items()}

        available = get_available_actions(
            State(
                product_id=brief.product_id,
                step=0,
                current_quarter=0,
                brief=brief,
                program_tree=self.tree,
                docs_available=[],
                constraints={},
                current_kpis=kpis,
                budget_remaining=brief.budget_limit,
                actions_taken=[],
                current_indication="",
            ),
            hidden,
            all_template_ids=None,  # Stage 0: all templates available
        )

        self.tree.candidate_next_templates = available

        return State(
            product_id=brief.product_id,
            step=0,
            current_quarter=0,
            brief=brief,
            program_tree=self.tree,
            docs_available=[],
            constraints={"quarter_limit": brief.quarter_limit},
            current_kpis=kpis,
            budget_remaining=brief.budget_limit,
            actions_taken=[],
            current_indication=self._current_indication,
        )

    def step(self, state: State, action: StrategyAction) -> tuple[Transition, list[Doc]]:
        """Execute one step: apply action, compute outcome, generate docs.

        Returns the transition and list of evidence docs generated.
        """
        assert self.hidden is not None
        assert self.brief is not None
        assert self.tree is not None

        template_id = action.current_step.template_id
        template = TEMPLATE_REGISTRY[template_id]

        # Determine target segment from action parameters
        target_segment = action.parameters.get("target_segment_name", None)
        if isinstance(target_segment, float):
            seg_idx = int(target_segment) % len(self.brief.segment_names)
            target_segment = self.brief.segment_names[seg_idx]

        # Compute outcome with indication viability multiplier
        # Stage 0 is indication-independent: viability = 1.0 (preclinical)
        step_rng = Random(self.rng.randint(0, 2**32 - 1))
        old_stage = self.tree.current_stage
        if old_stage == 0 or not self._current_indication:
            ind_viab = 1.0
        else:
            ind_viab = self.hidden.indication_viabilities.get(self._current_indication, 1.0)
        outcome = compute_outcome(
            state, template, self.hidden, target_segment, step_rng,
            indication_viability=ind_viab,
        )

        # Update KPIs (conversion/churn via deltas, revenue via formula)
        new_conversion = max(0.001, min(0.99, state.current_kpis["conversion_rate"] + outcome.conversion_delta))
        new_churn = max(0.001, min(0.99, state.current_kpis["churn_rate"] + outcome.churn_delta))
        # Market size: grows/shrinks based on action's market_delta
        new_market_size = max(1000.0, state.current_kpis.get("market_size", float(self.hidden.market_size)) * (1.0 + outcome.market_delta))

        # Update budget
        cost = template.cost * self.brief.budget_limit
        new_budget = max(0.0, state.budget_remaining - cost)

        # Advance time
        new_step = state.step + 1
        new_quarter = state.current_quarter + template.duration_quarters

        # Process gate decision — policy controls stage progression unconditionally
        new_stage = old_stage
        at_stage_boundary = False

        indication_switched = False
        if action.gate_decision is not None:
            if action.gate_decision.decision == "go":
                if old_stage == 0:
                    # Stage 0→1: enter an indication
                    new_stage = 1
                    at_stage_boundary = True
                    target_ind = action.gate_decision.pivot_target_indication
                    if (
                        target_ind
                        and target_ind in self.hidden.indication_viabilities
                    ):
                        self._current_indication = target_ind
                    else:
                        # Default to first indication
                        self._current_indication = self.brief.indication_names[0]
                    self._indication_stages[self._current_indication] = 1
                else:
                    new_stage = min(old_stage + 1, 4)
                    at_stage_boundary = new_stage > old_stage
            elif action.gate_decision.decision == "pivot":
                if old_stage == 0:
                    # Pivot at stage 0 is a no-op (verifier should reject it)
                    pass
                else:
                    # Check for indication switch
                    target_ind = action.gate_decision.pivot_target_indication
                    if (
                        target_ind
                        and target_ind != self._current_indication
                        and target_ind in self.hidden.indication_viabilities
                    ):
                        # Save current indication's stage
                        self._indication_stages[self._current_indication] = old_stage
                        self._indication_gate_history[self._current_indication] = dict(self.tree.gate_history)
                        # Switch to target indication
                        self._current_indication = target_ind
                        # Restore target indication's stage (min 1, never stage 0)
                        restored = self._indication_stages.get(target_ind, 0)
                        if action.gate_decision.pivot_target_stage is not None:
                            new_stage = max(1, min(restored, action.gate_decision.pivot_target_stage))
                        else:
                            new_stage = max(1, restored)
                        self._indication_switches += 1
                        indication_switched = True
                    else:
                        # Same-indication pivot (stage drops back, never to 0)
                        if action.gate_decision.pivot_target_stage is not None:
                            new_stage = max(1, min(old_stage, action.gate_decision.pivot_target_stage))
                        else:
                            new_stage = max(1, old_stage - 1)
            elif action.gate_decision.decision == "no_go":
                self._no_go_issued = True

        # Track quarters at stage 4 for revenue cliff
        if new_stage >= 4:
            self._quarters_at_stage4 += template.duration_quarters

        # Revenue from formula: base_price * market_size * stage_reach * conversion * competitor_factor
        quarter_limit = state.constraints.get("quarter_limit", self.brief.quarter_limit)
        stage_reach = self._STAGE_REACH.get(new_stage, 0.0)
        competitor_factor = max(0.1, 1.0 - self.hidden.competitor_threat * (new_quarter / max(quarter_limit, 1)) * 0.5)
        if new_stage == 4 and self._quarters_at_stage4 > self.hidden.exclusivity_quarters:
            excess = self._quarters_at_stage4 - self.hidden.exclusivity_quarters
            competitor_factor *= 0.3 ** excess
        revenue = self.hidden.base_price * new_market_size * stage_reach * new_conversion * competitor_factor

        # Cumulative tracking
        old_cumulative_rev = state.current_kpis.get("cumulative_revenue", 0.0)
        cumulative_revenue = old_cumulative_rev + revenue * template.duration_quarters
        cumulative_cost = self.brief.budget_limit - new_budget
        profit = cumulative_revenue - cumulative_cost

        # Pop benefit: accessible population * conversion (analogue: patients who benefit)
        pop_benefit = new_market_size * stage_reach * new_conversion

        # Cumulative pop benefit (person-quarters of benefit over programme life)
        old_cumulative_pop = state.current_kpis.get("cumulative_pop_benefit", 0.0)
        cumulative_pop_benefit = old_cumulative_pop + pop_benefit * template.duration_quarters

        new_kpis = {
            "conversion_rate": new_conversion,
            "churn_rate": new_churn,
            "revenue": revenue,
            "market_size": new_market_size,
            "pop_benefit": pop_benefit,
            "cumulative_revenue": cumulative_revenue,
            "cumulative_cost": cumulative_cost,
            "profit": profit,
            "cumulative_pop_benefit": cumulative_pop_benefit,
        }

        # Enforce policy's declared stop conditions
        for sc in action.stop_conditions:
            kpi_val = new_kpis.get(sc.metric)
            if kpi_val is None:
                continue
            triggered = False
            if sc.operator == ">" and kpi_val > sc.threshold:
                triggered = True
            elif sc.operator == "<" and kpi_val < sc.threshold:
                triggered = True
            elif sc.operator == ">=" and kpi_val >= sc.threshold:
                triggered = True
            elif sc.operator == "<=" and kpi_val <= sc.threshold:
                triggered = True

            if triggered and sc.action_if_triggered == "stop_program":
                self._no_go_issued = True
                break

        # Update program tree
        node_id = f"action_{new_step}"
        new_node = ProgramNode(
            node_id=node_id,
            step=new_step,
            quarter=new_quarter,
            node_type="experiment",
            template_id=template_id,
            parameters=dict(action.parameters),
            metrics={
                "conversion_delta": outcome.conversion_delta,
                "churn_delta": outcome.churn_delta,
                "revenue_delta": outcome.revenue_delta,
            },
            stage=new_stage,
        )

        updated_nodes = list(self.tree.nodes) + [new_node]
        updated_observed = list(self.tree.observed_path_node_ids) + [node_id]
        new_actions_taken = list(state.actions_taken) + [template_id]

        # Update gate history (per-indication)
        if indication_switched:
            # Restore gate history for new indication
            new_gate_history = dict(self._indication_gate_history.get(self._current_indication, {}))
        else:
            new_gate_history = dict(self.tree.gate_history)
        if action.gate_decision is not None and not indication_switched:
            new_gate_history[old_stage] = action.gate_decision.decision

        # Update indication stages
        self._indication_stages[self._current_indication] = new_stage
        new_indication_stages = dict(self._indication_stages)
        new_indication_gate_history = {k: dict(v) for k, v in self._indication_gate_history.items()}
        new_indication_gate_history[self._current_indication] = dict(new_gate_history)

        # Filter available actions by current indication's templates
        # If no indication set (stage 0), all templates are available
        if self._current_indication:
            indication_tpls = self.hidden.indication_templates.get(self._current_indication)
        else:
            indication_tpls = None

        # Build next state (preliminary, for computing available actions)
        next_tree = ProgramTree(
            product_id=state.product_id,
            nodes=updated_nodes,
            edges=list(self.tree.edges),
            current_node_id=node_id,
            current_stage=new_stage,
            candidate_next_templates=[],
            observed_path_node_ids=updated_observed,
            gate_history=new_gate_history,
            current_indication=self._current_indication,
            indication_stages=new_indication_stages,
            indication_gate_history=new_indication_gate_history,
        )

        next_state_prelim = State(
            product_id=state.product_id,
            step=new_step,
            current_quarter=new_quarter,
            brief=self.brief,
            program_tree=next_tree,
            docs_available=list(state.docs_available),
            constraints=state.constraints,
            current_kpis=new_kpis,
            budget_remaining=new_budget,
            actions_taken=new_actions_taken,
            current_indication=self._current_indication,
        )

        # Generate evidence docs
        docs = generate_evidence_docs(
            state=next_state_prelim,
            outcome=outcome,
            brief=self.brief,
            template_name=template.name,
            competitor_threat=self.hidden.competitor_threat,
            step=new_step,
            quarter=new_quarter,
            rng=Random(self.rng.randint(0, 2**32 - 1)),
            at_stage_boundary=at_stage_boundary,
        )
        for doc in docs:
            self._docs_store[doc.doc_id] = doc

        # Compute available actions for next state (filtered by indication)
        available = get_available_actions(
            next_state_prelim, self.hidden,
            all_template_ids=indication_tpls,
        )

        # Finalize next state
        final_tree = ProgramTree(
            product_id=state.product_id,
            nodes=updated_nodes,
            edges=list(self.tree.edges),
            current_node_id=node_id,
            current_stage=new_stage,
            candidate_next_templates=available,
            observed_path_node_ids=updated_observed,
            gate_history=new_gate_history,
            current_indication=self._current_indication,
            indication_stages=new_indication_stages,
            indication_gate_history=new_indication_gate_history,
        )

        next_state = State(
            product_id=state.product_id,
            step=new_step,
            current_quarter=new_quarter,
            brief=self.brief,
            program_tree=final_tree,
            docs_available=[d.doc_id for d in docs],
            constraints=state.constraints,
            current_kpis=new_kpis,
            budget_remaining=new_budget,
            actions_taken=new_actions_taken,
            current_indication=self._current_indication,
        )

        # Update internal tree reference
        self.tree = next_state.program_tree

        done = self.is_done(next_state)

        # Reward: normalized profit delta + normalized cumulative pop_benefit delta
        old_profit = state.current_kpis.get("profit", 0.0)
        old_cumulative_pop_kpi = state.current_kpis.get("cumulative_pop_benefit", 0.0)
        profit_delta = profit - old_profit
        cumulative_pop_benefit_delta = cumulative_pop_benefit - old_cumulative_pop_kpi
        profit_normalizer = self.hidden.base_price * self.hidden.market_size * quarter_limit
        pop_normalizer = self.hidden.market_size * quarter_limit

        reward = compute_reward(
            profit_delta, cumulative_pop_benefit_delta,
            profit_normalizer, pop_normalizer,
            churn_rate=new_churn,
            churn_ceiling=CHURN_CEILINGS.get(self.hidden.area, 1.0),
        )

        transition = Transition(
            state=state,
            action=action,
            outcome=outcome,
            next_state=next_state,
            reward=reward,
            done=done,
        )

        return transition, docs

    def is_done(self, state: State) -> bool:
        """Check if the episode should terminate."""
        if self._no_go_issued:
            return True
        quarter_limit = state.constraints.get("quarter_limit", state.brief.quarter_limit)
        if state.current_quarter >= quarter_limit:
            return True
        if state.budget_remaining <= 0:
            return True
        # Stuck: only skip available and been skipping too much
        available = state.program_tree.candidate_next_templates
        if len(available) <= 1 and "skip" in available:
            skip_count = sum(1 for a in state.actions_taken if a == "skip")
            if skip_count >= 3:
                return True
        return False

    def get_terminated_reason(self, state: State) -> str:
        if self._no_go_issued:
            return "no_go_termination"
        quarter_limit = state.constraints.get("quarter_limit", state.brief.quarter_limit)
        if state.current_quarter >= quarter_limit:
            return "quarter_limit_reached"
        if state.budget_remaining <= 0:
            return "budget_exhausted"
        return "no_actions"

    def get_doc(self, doc_id: str) -> Doc | None:
        return self._docs_store.get(doc_id)

    def get_all_docs(self) -> dict[str, Doc]:
        return dict(self._docs_store)
