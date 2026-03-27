"""Optimal policy via beam search over the deterministic simulator."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from random import Random

from productsim.schemas.evidence import Doc
from productsim.schemas.product import ProductBrief, ProductHidden
from productsim.schemas.state import (
    PlannedStep,
    StageGateDecision,
    State,
    StrategyAction,
)
from productsim.policies.base import BasePolicy
from productsim.sim.environment import Environment

logger = logging.getLogger("productsim")


def _fork_env(env: Environment) -> Environment:
    """Lightweight fork of environment for beam search.

    Shares immutable objects (hidden, brief) and copies mutable state.
    Skips docs_store contents since docs don't affect outcome computation.
    """
    fork = object.__new__(Environment)
    fork.hidden = env.hidden
    fork.brief = env.brief
    fork.rng = Random()
    fork.rng.setstate(env.rng.getstate())
    fork.tree = env.tree  # step() creates new trees, so sharing is safe
    fork._docs_store = {}
    fork._no_go_issued = env._no_go_issued
    fork._quarters_at_stage4 = env._quarters_at_stage4
    fork._current_indication = env._current_indication
    fork._indication_stages = dict(env._indication_stages)
    fork._indication_gate_history = {k: dict(v) for k, v in env._indication_gate_history.items()}
    fork._indication_switches = env._indication_switches
    return fork


@dataclass
class _Beam:
    """A beam in the search: env state + action history + score."""

    env: Environment
    state: State
    actions: list[tuple[str, StageGateDecision | None]]
    total_reward: float
    done: bool


class OptimalPolicy(BasePolicy):
    """Compute globally optimal action sequence via beam search.

    Unlike InformedGreedyPolicy (one-step lookahead), this explores the full
    action tree to find the highest-reward trajectory.

    The simulator is deterministic given the same seed and actions, so beam
    search finds the true optimal trajectory for each product.
    """

    name = "optimal"

    def __init__(self, beam_width: int = 200):
        self.beam_width = beam_width
        self._precomputed: dict[str, list[tuple[str, StageGateDecision | None]]] = {}

    def precompute(
        self, hidden: ProductHidden, brief: ProductBrief, seed: int
    ) -> float:
        """Run beam search to find optimal action sequence for this product.

        Returns the optimal total reward found.
        """
        # Initialize environment
        env = Environment()
        initial_state = env.reset(hidden, brief, seed)

        # Handle step 0 initial docs (to match generate_trajectory's RNG usage)
        from productsim.schemas.state import Outcome
        from productsim.sim.evidence_generator import generate_evidence_docs

        dummy_outcome = Outcome(
            conversion_delta=0.0, churn_delta=0.0, revenue_delta=0.0
        )
        initial_docs = generate_evidence_docs(
            state=initial_state,
            outcome=dummy_outcome,
            brief=brief,
            template_name="Initial Assessment",
            competitor_threat=hidden.competitor_threat,
            step=0,
            quarter=0,
            rng=Random(seed + 1000),
        )
        for doc in initial_docs:
            env._docs_store[doc.doc_id] = doc
        initial_state.docs_available = [d.doc_id for d in initial_docs]

        # Initialize beam
        beams: list[_Beam] = [
            _Beam(
                env=env,
                state=initial_state,
                actions=[],
                total_reward=0.0,
                done=False,
            )
        ]

        # Beam search loop
        iteration = 0
        while any(not b.done for b in beams):
            iteration += 1
            if iteration > 30:
                break

            next_beams: list[_Beam] = []

            for beam in beams:
                if beam.done:
                    next_beams.append(beam)
                    continue

                available = beam.state.program_tree.candidate_next_templates
                if not available:
                    beam.done = True
                    next_beams.append(beam)
                    continue

                stage = beam.state.program_tree.current_stage

                # Try each available action with various gate decisions
                for tid in available:
                    gate_options: list[StageGateDecision | None] = []

                    if stage == 0:
                        # Stage 0: only "go" with indication choice (enter clinical)
                        # No pivot at stage 0, no no_go at stage 0 (haven't started yet)
                        gate_options.append(None)  # stay at stage 0
                        if hidden is not None and hidden.indication_viabilities:
                            for ind_name in hidden.indication_viabilities:
                                gate_options.append(
                                    StageGateDecision(
                                        gate_id="gate_0",
                                        decision="go",
                                        rationale="beam_search_enter_indication",
                                        pivot_target_indication=ind_name,
                                    )
                                )
                        else:
                            gate_options.append(
                                StageGateDecision(
                                    gate_id="gate_0",
                                    decision="go",
                                    rationale="beam_search",
                                )
                            )
                    else:
                        # Stages 1+: full gate options
                        gate_options.extend([
                            None,
                            StageGateDecision(
                                gate_id=f"gate_{stage}",
                                decision="go",
                                rationale="beam_search",
                            ),
                            StageGateDecision(
                                gate_id=f"gate_{stage}",
                                decision="no_go",
                                rationale="beam_search",
                            ),
                        ])
                        # Same-indication pivots: try all valid target stages (1 to stage-1)
                        for target_stage in range(1, stage):
                            gate_options.append(
                                StageGateDecision(
                                    gate_id=f"gate_{stage}",
                                    decision="pivot",
                                    rationale="beam_search",
                                    pivot_target_stage=target_stage,
                                )
                            )
                        # Indication switch pivots (one per alternative indication, with stage targets)
                        if hidden is not None and hidden.indication_viabilities:
                            for ind_name in hidden.indication_viabilities:
                                if ind_name != beam.env._current_indication:
                                    # Try pivoting to indication at stage 1 (default)
                                    gate_options.append(
                                        StageGateDecision(
                                            gate_id=f"gate_{stage}",
                                            decision="pivot",
                                            rationale="beam_search_indication_switch",
                                            pivot_target_indication=ind_name,
                                            pivot_target_stage=1,
                                        )
                                    )
                                    # Also try stage 2 if valid
                                    if stage > 2:
                                        gate_options.append(
                                            StageGateDecision(
                                                gate_id=f"gate_{stage}",
                                                decision="pivot",
                                                rationale="beam_search_indication_switch",
                                                pivot_target_indication=ind_name,
                                                pivot_target_stage=2,
                                            )
                                        )

                    for gate in gate_options:
                        branch_env = _fork_env(beam.env)

                        action = StrategyAction(
                            action_id=str(uuid.uuid4()),
                            current_step=PlannedStep(
                                template_id=tid,
                                rationale="beam_search_optimal",
                            ),
                            gate_decision=gate,
                            stop_conditions=self._default_stop_conditions(),
                            parameters={},
                        )

                        try:
                            transition, _ = branch_env.step(beam.state, action)
                        except Exception:
                            continue

                        gate_record = gate
                        new_actions = list(beam.actions) + [(tid, gate_record)]
                        new_total = beam.total_reward + transition.reward

                        next_beams.append(
                            _Beam(
                                env=branch_env,
                                state=transition.next_state,
                                actions=new_actions,
                                total_reward=new_total,
                                done=transition.done,
                            )
                        )

            # Prune to beam_width: keep all done beams + top active beams
            done_beams = [b for b in next_beams if b.done]
            active_beams = [b for b in next_beams if not b.done]
            active_beams.sort(key=lambda b: b.total_reward, reverse=True)

            beams = done_beams + active_beams[: self.beam_width]

            if all(b.done for b in beams):
                break

        # Select best beam
        if not beams:
            self._precomputed[brief.product_id] = []
            logger.warning(f"Optimal beam search found no beams for {brief.product_id[:8]}")
            return 0.0
        best = max(beams, key=lambda b: b.total_reward)
        self._precomputed[brief.product_id] = best.actions

        logger.info(
            f"Optimal beam search for {brief.product_id[:8]}: "
            f"reward={best.total_reward:.4f}, steps={len(best.actions)}"
        )
        return best.total_reward

    def select_action(
        self,
        state: State,
        docs: list[Doc],
        rng: Random,
        hidden: ProductHidden | None = None,
    ) -> StrategyAction:
        """Look up precomputed action for this product + step."""
        actions = self._precomputed.get(state.product_id, [])

        if state.step < len(actions):
            tid, gate = actions[state.step]
            # Add citations from available docs
            citations = self._make_citations_from_dashboard(docs)
            return StrategyAction(
                action_id=self._make_action_id(),
                current_step=PlannedStep(
                    template_id=tid, rationale="optimal_beam_search"
                ),
                gate_decision=gate,
                stop_conditions=self._default_stop_conditions(),
                citations=citations,
                parameters={},
            )

        # Fallback: skip
        return StrategyAction(
            action_id=self._make_action_id(),
            current_step=PlannedStep(
                template_id="skip", rationale="optimal_fallback"
            ),
            stop_conditions=self._default_stop_conditions(),
            parameters={},
        )
