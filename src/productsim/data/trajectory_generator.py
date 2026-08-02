"""Roll out policies to generate trajectory data."""

from __future__ import annotations

import logging
import uuid
from random import Random

from productsim.schemas.evidence import Doc
from productsim.schemas.product import ProductBrief, ProductHidden
from productsim.schemas.state import Trajectory, Transition
from productsim.policies.base import BasePolicy
from productsim.sim.environment import Environment

logger = logging.getLogger("productsim")


def generate_trajectory(
    hidden: ProductHidden,
    brief: ProductBrief,
    policy: BasePolicy,
    seed: int,
) -> Trajectory:
    """Run one episode for a product with a given policy.

    Returns a full Trajectory with all transitions.
    """
    env = Environment()
    state = env.reset(hidden, brief, seed)
    rng = Random(seed)

    transitions: list[Transition] = []
    total_reward = 0.0

    while not env.is_done(state):
        # Get docs for current step (from previous step's output, or empty for step 0)
        available_docs: list[Doc] = []
        if state.docs_available:
            for doc_id in state.docs_available:
                doc = env.get_doc(doc_id)
                if doc is not None:
                    available_docs.append(doc)

        # For step 0, generate initial docs so policy has something to cite
        if state.step == 0 and not available_docs:
            from productsim.schemas.state import Outcome
            from productsim.sim.evidence_generator import generate_evidence_docs

            dummy_outcome = Outcome(
                conversion_delta=0.0,
                churn_delta=0.0,
                revenue_delta=0.0,
            )
            available_docs = generate_evidence_docs(
                state=state,
                outcome=dummy_outcome,
                brief=brief,
                template_name="Initial Assessment",
                competitor_threat=hidden.competitor_threat,
                step=0,
                quarter=0,
                rng=Random(seed + 1000),
            )
            for doc in available_docs:
                env._docs_store[doc.doc_id] = doc
            state.docs_available = [d.doc_id for d in available_docs]

        # Policy selects action
        action = policy.select_action(state, available_docs, rng, hidden)

        # Environment step
        transition, new_docs = env.step(state, action)

        transitions.append(transition)
        total_reward += transition.reward
        state = transition.next_state

    terminated_reason = env.get_terminated_reason(state)

    # Collect all docs for grounding verification
    all_docs = {
        doc_id: doc.model_dump()
        for doc_id, doc in env.get_all_docs().items()
    }

    return Trajectory(
        trajectory_id=str(uuid.uuid4()),
        product_id=brief.product_id,
        policy_name=policy.name,
        seed=seed,
        transitions=transitions,
        total_reward=round(total_reward, 6),
        final_kpis=dict(state.current_kpis),
        terminated_reason=terminated_reason,
        docs_store=all_docs,
    )


def generate_trajectories(
    products: list[tuple[ProductHidden, ProductBrief]],
    policies: list[BasePolicy],
    episodes_per_product: int = 1,
    base_seed: int = 0,
) -> list[Trajectory]:
    """Generate trajectories for all products x policies."""
    trajectories: list[Trajectory] = []
    total = len(products) * len(policies) * episodes_per_product

    for prod_idx, (hidden, brief) in enumerate(products):
        for policy in policies:
            for ep in range(episodes_per_product):
                seed = base_seed + prod_idx * 1000 + hash(policy.name) % 100 + ep
                traj = generate_trajectory(hidden, brief, policy, seed)
                trajectories.append(traj)
                if len(trajectories) % 50 == 0:
                    logger.info(f"Generated {len(trajectories)}/{total} trajectories")

    return trajectories
