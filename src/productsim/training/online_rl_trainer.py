"""Online DQN trainer: interacts with the environment to collect experience."""

from __future__ import annotations

import logging
import uuid
from collections import deque
from random import Random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from productsim.schemas.evidence import Doc
from productsim.schemas.product import ProductBrief, ProductHidden
from productsim.schemas.state import (
    Outcome,
    PlannedStep,
    StageGateDecision,
    StopCondition,
    StrategyAction,
)
from productsim.sim.action_registry import ALL_TEMPLATE_IDS, NUM_ACTIONS
from productsim.sim.environment import Environment
from productsim.sim.evidence_generator import generate_evidence_docs
from productsim.training.features import STATE_DIM, featurize_state
from productsim.training.networks import MAX_INDICATIONS, MultiHeadQNetwork, NUM_GATE_DECISIONS, NUM_STAGES

logger = logging.getLogger("productsim")

_GATE_DECISIONS = ["go", "no_go", "pivot"]


class ReplayBuffer:
    """Fixed-size circular replay buffer for DQN transitions."""

    def __init__(self, capacity: int = 50_000) -> None:
        self.buffer: deque[tuple[
            np.ndarray, int, int, int, int, int, float, np.ndarray, bool
        ]] = deque(maxlen=capacity)

    def push(
        self,
        state: np.ndarray,
        action_idx: int,
        gate_idx: int,
        indication_idx: int,
        stage_pivot_idx: int,
        plan_len: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self.buffer.append((state, action_idx, gate_idx, indication_idx, stage_pivot_idx, plan_len, reward, next_state, done))

    def sample(self, batch_size: int, rng: Random) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor,
    ]:
        indices = rng.sample(range(len(self.buffer)), min(batch_size, len(self.buffer)))
        batch = [self.buffer[i] for i in indices]

        states = torch.tensor(np.array([b[0] for b in batch]), dtype=torch.float32)
        actions = torch.tensor([b[1] for b in batch], dtype=torch.long)
        gates = torch.tensor([b[2] for b in batch], dtype=torch.long)
        indications = torch.tensor([b[3] for b in batch], dtype=torch.long)
        stage_pivots = torch.tensor([b[4] for b in batch], dtype=torch.long)
        plans = torch.tensor([b[5] for b in batch], dtype=torch.float32)
        rewards = torch.tensor([b[6] for b in batch], dtype=torch.float32)
        next_states = torch.tensor(np.array([b[7] for b in batch]), dtype=torch.float32)
        dones = torch.tensor([float(b[8]) for b in batch], dtype=torch.float32)

        return states, actions, gates, indications, stage_pivots, plans, rewards, next_states, dones

    def __len__(self) -> int:
        return len(self.buffer)


class DQNTrainer:
    """Online DQN trainer that interacts with the environment."""

    def __init__(
        self,
        hidden: int = 128,
        lr: float = 1e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        lambda_gate: float = 0.5,
        lambda_indication: float = 0.3,
        lambda_plan: float = 0.2,
        buffer_size: int = 50_000,
        batch_size: int = 64,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        seed: int = 42,
    ) -> None:
        torch.manual_seed(seed)
        self.q_net = MultiHeadQNetwork(hidden=hidden)
        self.q_target = MultiHeadQNetwork(hidden=hidden)
        self.q_target.load_state_dict(self.q_net.state_dict())
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)

        self.gamma = gamma
        self.tau = tau
        self.lambda_gate = lambda_gate
        self.lambda_indication = lambda_indication
        self.lambda_plan = lambda_plan
        self.batch_size = batch_size
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.seed = seed

        self.buffer = ReplayBuffer(capacity=buffer_size)
        self.history: list[dict[str, float]] = []
        self.irl_reward_model = None  # optional: set to IRLRewardModel for IRL rewards

    def _compute_reward(
        self, transition_reward: float, state_features: np.ndarray, action_idx: int,
    ) -> float:
        """Compute reward: use IRL model if set, otherwise hand-coded."""
        if self.irl_reward_model is not None:
            s_t = torch.tensor(state_features, dtype=torch.float32).unsqueeze(0)
            a_t = F.one_hot(torch.tensor([action_idx], dtype=torch.long), NUM_ACTIONS).float()
            with torch.no_grad():
                return self.irl_reward_model(s_t, a_t).item()
        return transition_reward

    def _select_action_epsilon_greedy(
        self,
        state_features: np.ndarray,
        available: list[str],
        num_indications: int,
        current_stage: int,
        epsilon: float,
        rng: Random,
    ) -> tuple[int, int, int, int, int]:
        """Select action index, gate index, indication index, stage pivot, and plan length.

        Returns (action_idx, gate_idx, indication_idx, stage_pivot_idx, plan_len).
        """
        available_set = set(available)

        if rng.random() < epsilon:
            # Random action from available
            available_indices = [
                i for i, tid in enumerate(ALL_TEMPLATE_IDS)
                if tid in available_set
            ]
            action_idx = rng.choice(available_indices) if available_indices else 0
            gate_idx = rng.randint(0, NUM_GATE_DECISIONS - 1)
            indication_idx = rng.randint(0, max(num_indications - 1, 0))
            # Stage pivot: random valid target (1 to current_stage, never 0)
            stage_pivot_idx = rng.randint(1, max(current_stage, 1))
            plan_len = rng.randint(0, 3)
        else:
            with torch.no_grad():
                s = torch.tensor(state_features, dtype=torch.float32).unsqueeze(0)
                q_values, gate_logits, plan_pred, indication_logits, stage_pivot_logits = self.q_net(s)
                scores = q_values.squeeze(0)

                # Mask unavailable actions
                for i, tid in enumerate(ALL_TEMPLATE_IDS):
                    if tid not in available_set:
                        scores[i] = float("-inf")

                action_idx = int(scores.argmax().item())
                gate_idx = int(gate_logits.squeeze(0).argmax().item())

                # Mask invalid indications
                ind_scores = indication_logits.squeeze(0).clone()
                for i in range(MAX_INDICATIONS):
                    if i >= num_indications:
                        ind_scores[i] = float("-inf")
                indication_idx = int(ind_scores.argmax().item())

                # Stage pivot: mask invalid stages (0 is never valid, stages >= current invalid for pivot)
                sp_scores = stage_pivot_logits.squeeze(0).clone()
                sp_scores[0] = float("-inf")  # Never target stage 0
                for i in range(NUM_STAGES):
                    if i >= current_stage:
                        sp_scores[i] = float("-inf")
                # If all masked (e.g., at stage 0 or 1), default to stage 1
                if sp_scores.max() == float("-inf"):
                    stage_pivot_idx = 1
                else:
                    stage_pivot_idx = int(sp_scores.argmax().item())

                plan_len = max(0, min(3, int(round(plan_pred.item()))))

        return action_idx, gate_idx, indication_idx, stage_pivot_idx, plan_len

    def _build_strategy_action(
        self,
        action_idx: int,
        gate_idx: int,
        indication_idx: int,
        stage_pivot_idx: int,
        plan_len: int,
        state_features: np.ndarray,
        available: list[str],
        docs: list[Doc],
        current_stage: int,
        indication_names: list[str],
        current_indication: str,
    ) -> StrategyAction:
        """Build a StrategyAction from network outputs."""
        template_id = ALL_TEMPLATE_IDS[action_idx]

        # Citations from dashboard
        dashboard = next((d for d in docs if d.doc_type == "dashboard"), None)
        citations = []
        if dashboard is not None:
            from productsim.schemas.evidence import Citation
            for span in dashboard.spans:
                if span.field_path in ("conversion_delta", "churn_delta", "revenue_delta"):
                    citations.append(Citation(
                        doc_id=dashboard.doc_id,
                        start_char=span.start,
                        end_char=span.end,
                        quoted_text=span.text,
                        field_path=span.field_path,
                        value_extracted=span.text,
                    ))

        # Gate decision with indication pivot and stage pivot support
        gate_decision = None
        if gate_idx < len(_GATE_DECISIONS):
            pivot_target_indication = None
            pivot_target_stage = None
            decision = _GATE_DECISIONS[gate_idx]

            if decision == "go" and current_stage == 0 and indication_names:
                # Stage 0→1: entering an indication
                if indication_idx < len(indication_names):
                    pivot_target_indication = indication_names[indication_idx]

            elif decision == "pivot" and indication_names:
                # Select target indication from the indication head
                if indication_idx < len(indication_names):
                    target_name = indication_names[indication_idx]
                    if target_name != current_indication:
                        pivot_target_indication = target_name
                # Set target stage from stage pivot head
                pivot_target_stage = max(1, min(stage_pivot_idx, current_stage - 1)) if current_stage > 1 else 1

            gate_decision = StageGateDecision(
                gate_id=f"gate_stage_{current_stage}",
                decision=decision,  # type: ignore[arg-type]
                rationale="DQN gate decision",
                citations=citations[:1] if citations else [],
                pivot_target_indication=pivot_target_indication,
                pivot_target_stage=pivot_target_stage,
            )

        # Future plan from Q-value ranking
        future_plan: list[PlannedStep] = []
        if plan_len > 0:
            with torch.no_grad():
                s = torch.tensor(state_features, dtype=torch.float32).unsqueeze(0)
                q_values, _, _, _, _ = self.q_net(s)
                scores = q_values.squeeze(0).clone()
                available_set = set(available)
                for i, tid in enumerate(ALL_TEMPLATE_IDS):
                    if tid not in available_set:
                        scores[i] = float("-inf")
                sorted_indices = torch.argsort(scores, descending=True)
                for fi in range(1, plan_len + 1):
                    if fi < len(sorted_indices):
                        idx = int(sorted_indices[fi].item())
                        if scores[idx] > float("-inf"):
                            future_plan.append(PlannedStep(
                                template_id=ALL_TEMPLATE_IDS[idx],
                                rationale="DQN planned step",
                            ))

        stop_conditions = [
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

        return StrategyAction(
            action_id=str(uuid.uuid4()),
            current_step=PlannedStep(
                template_id=template_id,
                rationale="DQN policy selection",
            ),
            gate_decision=gate_decision,
            future_plan=future_plan,
            stop_conditions=stop_conditions,
            citations=citations,
            parameters={},
        )

    def collect_episode(
        self,
        hidden: ProductHidden,
        brief: ProductBrief,
        epsilon: float,
        ep_seed: int,
    ) -> float:
        """Collect one episode of experience into the replay buffer.

        Returns the total episode reward.
        """
        env = Environment()
        state = env.reset(hidden, brief, ep_seed)
        rng = Random(ep_seed)
        total_reward = 0.0

        indication_names = brief.indication_names
        num_indications = len(indication_names)

        # Generate initial docs for step 0
        available_docs: list[Doc] = []
        if state.step == 0:
            dummy_outcome = Outcome(
                conversion_delta=0.0, churn_delta=0.0, revenue_delta=0.0,
            )
            available_docs = generate_evidence_docs(
                state=state, outcome=dummy_outcome, brief=brief,
                template_name="Initial Assessment",
                competitor_threat=hidden.competitor_threat,
                step=0, quarter=0, rng=Random(ep_seed + 1000),
            )
            for doc in available_docs:
                env._docs_store[doc.doc_id] = doc
            state.docs_available = [d.doc_id for d in available_docs]

        while not env.is_done(state):
            # Get docs
            docs: list[Doc] = []
            for doc_id in state.docs_available:
                doc = env.get_doc(doc_id)
                if doc is not None:
                    docs.append(doc)
            if not docs:
                docs = available_docs  # fall back to initial docs

            features = featurize_state(state)
            available = list(state.program_tree.candidate_next_templates)

            current_stage = state.program_tree.current_stage
            action_idx, gate_idx, indication_idx, stage_pivot_idx, plan_len = self._select_action_epsilon_greedy(
                features, available, num_indications, current_stage, epsilon, rng,
            )

            action = self._build_strategy_action(
                action_idx, gate_idx, indication_idx, stage_pivot_idx, plan_len,
                features, available, docs, current_stage,
                indication_names, state.current_indication,
            )

            transition, new_docs = env.step(state, action)
            next_features = featurize_state(transition.next_state)

            # Determine indication target for replay buffer
            # If pivot with indication switch, target is the new indication
            # Otherwise, target is current indication
            ind_target = 0
            current_ind = state.current_indication
            if current_ind and current_ind in indication_names:
                ind_target = indication_names.index(current_ind)
            if (
                action.gate_decision
                and action.gate_decision.decision == "pivot"
                and action.gate_decision.pivot_target_indication
                and action.gate_decision.pivot_target_indication in indication_names
            ):
                ind_target = indication_names.index(action.gate_decision.pivot_target_indication)

            reward = self._compute_reward(transition.reward, features, action_idx)

            self.buffer.push(
                features, action_idx, gate_idx, ind_target, stage_pivot_idx, plan_len,
                reward, next_features, transition.done,
            )

            total_reward += reward
            state = transition.next_state
            available_docs = new_docs  # update for fallback

        return total_reward

    def train_step(self, rng: Random) -> float:
        """One gradient step on a mini-batch from the replay buffer.

        Returns the loss value.
        """
        if len(self.buffer) < self.batch_size:
            return 0.0

        states, actions, gates, indications, stage_pivots, plans, rewards, next_states, dones = self.buffer.sample(
            self.batch_size, rng,
        )

        self.q_net.train()

        # Forward pass
        q_all, gate_logits, plan_pred, indication_logits, stage_pivot_logits = self.q_net(states)
        q_taken = q_all.gather(1, actions.unsqueeze(1)).squeeze(1)

        # Target
        with torch.no_grad():
            q_next_all, _, _, _, _ = self.q_target(next_states)
            q_next_max = q_next_all.max(dim=1).values
            target = rewards + self.gamma * (1 - dones) * q_next_max

        # Losses
        td_loss = F.mse_loss(q_taken, target)
        gate_loss = F.cross_entropy(gate_logits, gates)
        indication_loss = F.cross_entropy(indication_logits, indications)
        stage_pivot_loss = F.cross_entropy(stage_pivot_logits, stage_pivots)
        plan_loss = F.mse_loss(plan_pred, plans)

        loss = (
            td_loss
            + self.lambda_gate * gate_loss
            + self.lambda_indication * indication_loss
            + 0.3 * stage_pivot_loss
            + self.lambda_plan * plan_loss
        )

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Soft update target network
        with torch.no_grad():
            for param, tp in zip(self.q_net.parameters(), self.q_target.parameters()):
                tp.data.copy_(self.tau * param.data + (1 - self.tau) * tp.data)

        return loss.item()

    def train(
        self,
        products: list[tuple[ProductHidden, ProductBrief]],
        episodes: int = 500,
        train_steps_per_episode: int = 4,
        log_interval: int = 50,
    ) -> list[dict[str, float]]:
        """Main training loop: alternate between collecting episodes and training.

        Args:
            products: List of (hidden, brief) tuples to train on.
            episodes: Total number of episodes to collect.
            train_steps_per_episode: Gradient steps per collected episode.
            log_interval: How often to log progress.

        Returns:
            Training history (list of dicts with episode stats).
        """
        self.history = []
        rng = Random(self.seed)
        n_products = len(products)

        for ep in range(episodes):
            # Decay epsilon linearly
            frac = min(1.0, ep / max(episodes * 0.8, 1))
            epsilon = self.epsilon_start + frac * (self.epsilon_end - self.epsilon_start)

            # Pick a random product
            prod_idx = rng.randint(0, n_products - 1)
            hidden, brief = products[prod_idx]
            ep_seed = self.seed + ep * 1000 + prod_idx

            # Collect episode
            ep_reward = self.collect_episode(hidden, brief, epsilon, ep_seed)

            # Train on replay buffer
            losses = []
            for _ in range(train_steps_per_episode):
                loss = self.train_step(rng)
                if loss > 0:
                    losses.append(loss)

            avg_loss = sum(losses) / max(len(losses), 1)

            self.history.append({
                "episode": ep,
                "reward": ep_reward,
                "loss": avg_loss,
                "epsilon": epsilon,
                "buffer_size": len(self.buffer),
            })

            if (ep + 1) % log_interval == 0:
                recent = self.history[-log_interval:]
                avg_reward = sum(h["reward"] for h in recent) / len(recent)
                avg_l = sum(h["loss"] for h in recent) / len(recent)
                logger.info(
                    f"DQN ep {ep+1}/{episodes} | "
                    f"avg_reward={avg_reward:.4f} | avg_loss={avg_l:.4f} | "
                    f"epsilon={epsilon:.3f} | buffer={len(self.buffer)}"
                )

        return self.history

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.q_net.state_dict(), path)
        logger.info(f"DQN model saved to {path}")

    def load(self, path: str | Path) -> None:
        self.q_net.load_state_dict(torch.load(path, weights_only=True))
        self.q_net.eval()
