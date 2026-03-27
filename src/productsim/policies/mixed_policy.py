"""Mixed policy: blends random, heuristic, and informed_greedy to create diverse logs."""

from __future__ import annotations

from random import Random

from productsim.schemas.evidence import Doc
from productsim.schemas.product import ProductHidden
from productsim.schemas.state import StrategyAction, State
from productsim.policies.base import BasePolicy
from productsim.policies.random_policy import RandomPolicy
from productsim.policies.heuristic_policy import HeuristicPolicy
from productsim.policies.informed_greedy_policy import InformedGreedyPolicy


class MixedPolicy(BasePolicy):
    """Mixture policy creating diverse offline logs.

    Weights intentionally favor heuristic to create imbalanced coverage.
    Informed greedy is used sparingly, and the mixture further suppresses rare
    templates by defaulting to random/heuristic more often.
    """

    name = "mixed"

    def __init__(
        self,
        weights: dict[str, float] | None = None,
    ) -> None:
        self._random = RandomPolicy()
        self._heuristic = HeuristicPolicy()
        self._informed_greedy = InformedGreedyPolicy()
        self._weights = weights or {"random": 0.3, "heuristic": 0.5, "informed_greedy": 0.2}

    def select_action(
        self,
        state: State,
        docs: list[Doc],
        rng: Random,
        hidden: ProductHidden | None = None,
    ) -> StrategyAction:
        roll = rng.random()
        cum = 0.0
        for policy_name, weight in self._weights.items():
            cum += weight
            if roll < cum:
                if policy_name == "random":
                    return self._random.select_action(state, docs, rng, hidden)
                elif policy_name == "heuristic":
                    return self._heuristic.select_action(state, docs, rng, hidden)
                else:
                    return self._informed_greedy.select_action(state, docs, rng, hidden)

        # Fallback
        return self._heuristic.select_action(state, docs, rng, hidden)
