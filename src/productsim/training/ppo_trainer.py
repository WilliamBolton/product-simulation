"""Proximal Policy Optimization (PPO) trainer with GAE and multi-head actor."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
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
from productsim.training.networks import (
    BCNetwork,
    MAX_INDICATIONS,
    NUM_GATE_DECISIONS,
    NUM_STAGES,
    ValueNetwork,
)

logger = logging.getLogger("productsim")

_GATE_DECISIONS = ["go", "no_go", "pivot"]


@dataclass
class RolloutStep:
    """One step of experience collected during rollout."""

    state: np.ndarray
    action_idx: int
    gate_idx: int
    indication_idx: int
    stage_pivot_idx: int
    plan_len: int
    reward: float
    done: bool
    log_prob: float
    value: float
    # For building StrategyAction
    available: list[str] = field(default_factory=list)


class PPOTrainer:
    """Online PPO trainer using BCNetwork as actor and ValueNetwork as critic."""

    def __init__(
        self,
        hidden: int = 128,
        lr_actor: float = 3e-4,
        lr_critic: float = 1e-3,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        entropy_coef: float = 0.01,
        vf_coef: float = 0.5,
        lambda_gate: float = 0.5,
        lambda_indication: float = 0.3,
        lambda_plan: float = 0.2,
        ppo_epochs: int = 4,
        mini_batch_size: int = 64,
        seed: int = 42,
    ) -> None:
        torch.manual_seed(seed)
        self.actor = BCNetwork(hidden=hidden)
        self.critic = ValueNetwork(hidden=hidden)

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=lr_critic)

        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.entropy_coef = entropy_coef
        self.vf_coef = vf_coef
        self.lambda_gate = lambda_gate
        self.lambda_indication = lambda_indication
        self.lambda_plan = lambda_plan
        self.ppo_epochs = ppo_epochs
        self.mini_batch_size = mini_batch_size
        self.seed = seed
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

    def _get_action_log_prob(
        self,
        state_tensor: torch.Tensor,
        available_mask: torch.Tensor,
        num_indications: int,
        current_stage: int,
    ) -> tuple[int, int, int, int, int, float]:
        """Sample action from actor and return (action, gate, ind, stage_pivot, plan, log_prob)."""
        with torch.no_grad():
            template_logits, gate_logits, plan_pred, indication_logits, stage_pivot_logits = self.actor(
                state_tensor.unsqueeze(0)
            )

        # Mask unavailable actions
        tl = template_logits.squeeze(0).clone()
        tl[~available_mask] = float("-inf")
        action_probs = F.softmax(tl, dim=-1)
        action_dist = torch.distributions.Categorical(action_probs)
        action_idx = action_dist.sample().item()
        action_log_prob = action_dist.log_prob(torch.tensor(action_idx)).item()

        # Gate
        gate_probs = F.softmax(gate_logits.squeeze(0), dim=-1)
        gate_idx = torch.distributions.Categorical(gate_probs).sample().item()

        # Indication (mask invalid)
        ind_logits = indication_logits.squeeze(0).clone()
        for i in range(MAX_INDICATIONS):
            if i >= num_indications:
                ind_logits[i] = float("-inf")
        ind_probs = F.softmax(ind_logits, dim=-1)
        indication_idx = torch.distributions.Categorical(ind_probs).sample().item()

        # Stage pivot (mask invalid: never 0, never >= current_stage for pivot)
        sp_logits = stage_pivot_logits.squeeze(0).clone()
        sp_logits[0] = float("-inf")
        for i in range(NUM_STAGES):
            if i >= current_stage:
                sp_logits[i] = float("-inf")
        if sp_logits.max() == float("-inf"):
            stage_pivot_idx = 1
        else:
            sp_probs = F.softmax(sp_logits, dim=-1)
            stage_pivot_idx = torch.distributions.Categorical(sp_probs).sample().item()

        plan_len = max(0, min(3, int(round(plan_pred.item()))))

        return action_idx, gate_idx, indication_idx, stage_pivot_idx, plan_len, action_log_prob

    def _compute_gae(
        self, rewards: list[float], values: list[float], dones: list[bool]
    ) -> tuple[list[float], list[float]]:
        """Compute GAE advantages and returns-to-go."""
        T = len(rewards)
        advantages = [0.0] * T
        returns = [0.0] * T

        last_gae = 0.0
        last_value = 0.0  # V(s_{T+1}) = 0 for terminal

        for t in reversed(range(T)):
            if dones[t]:
                next_value = 0.0
                last_gae = 0.0
            else:
                next_value = values[t + 1] if t + 1 < T else last_value

            delta = rewards[t] + self.gamma * next_value - values[t]
            last_gae = delta + self.gamma * self.gae_lambda * last_gae
            advantages[t] = last_gae
            returns[t] = advantages[t] + values[t]

        return advantages, returns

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
        """Build a StrategyAction from actor outputs."""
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

        gate_decision = None
        if gate_idx < len(_GATE_DECISIONS):
            pivot_target_indication = None
            pivot_target_stage = None
            decision = _GATE_DECISIONS[gate_idx]

            if decision == "go" and current_stage == 0 and indication_names:
                if indication_idx < len(indication_names):
                    pivot_target_indication = indication_names[indication_idx]
            elif decision == "pivot" and indication_names:
                if indication_idx < len(indication_names):
                    target_name = indication_names[indication_idx]
                    if target_name != current_indication:
                        pivot_target_indication = target_name
                pivot_target_stage = max(1, min(stage_pivot_idx, current_stage - 1)) if current_stage > 1 else 1

            gate_decision = StageGateDecision(
                gate_id=f"gate_stage_{current_stage}",
                decision=decision,
                rationale="PPO gate decision",
                citations=citations[:1] if citations else [],
                pivot_target_indication=pivot_target_indication,
                pivot_target_stage=pivot_target_stage,
            )

        future_plan: list[PlannedStep] = []
        if plan_len > 0:
            with torch.no_grad():
                s = torch.tensor(state_features, dtype=torch.float32).unsqueeze(0)
                template_logits, _, _, _, _ = self.actor(s)
                scores = template_logits.squeeze(0).clone()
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
                                rationale="PPO planned step",
                            ))

        stop_conditions = [
            StopCondition(metric="churn_rate", operator=">", threshold=0.15, action_if_triggered="pivot_to_retention"),
            StopCondition(metric="conversion_rate", operator="<", threshold=0.02, action_if_triggered="stop_program"),
        ]

        return StrategyAction(
            action_id=str(uuid.uuid4()),
            current_step=PlannedStep(template_id=template_id, rationale="PPO policy selection"),
            gate_decision=gate_decision,
            future_plan=future_plan,
            stop_conditions=stop_conditions,
            citations=citations,
            parameters={},
        )

    def collect_rollout(
        self,
        hidden: ProductHidden,
        brief: ProductBrief,
        ep_seed: int,
    ) -> tuple[list[RolloutStep], float]:
        """Collect one episode rollout. Returns (steps, total_reward)."""
        env = Environment()
        state = env.reset(hidden, brief, ep_seed)
        rng = Random(ep_seed)

        indication_names = brief.indication_names
        num_indications = len(indication_names)

        available_docs: list[Doc] = []
        if state.step == 0:
            dummy_outcome = Outcome(conversion_delta=0.0, churn_delta=0.0, revenue_delta=0.0)
            available_docs = generate_evidence_docs(
                state=state, outcome=dummy_outcome, brief=brief,
                template_name="Initial Assessment",
                competitor_threat=hidden.competitor_threat,
                step=0, quarter=0, rng=Random(ep_seed + 1000),
            )
            for doc in available_docs:
                env._docs_store[doc.doc_id] = doc
            state.docs_available = [d.doc_id for d in available_docs]

        steps: list[RolloutStep] = []
        total_reward = 0.0

        while not env.is_done(state):
            docs: list[Doc] = []
            for doc_id in state.docs_available:
                doc = env.get_doc(doc_id)
                if doc is not None:
                    docs.append(doc)
            if not docs:
                docs = available_docs

            features = featurize_state(state)
            available = list(state.program_tree.candidate_next_templates)
            current_stage = state.program_tree.current_stage

            # Build available mask
            available_set = set(available)
            avail_mask = torch.tensor(
                [tid in available_set for tid in ALL_TEMPLATE_IDS], dtype=torch.bool
            )

            state_tensor = torch.tensor(features, dtype=torch.float32)

            # Get value
            with torch.no_grad():
                value = self.critic(state_tensor.unsqueeze(0)).item()

            # Sample action
            action_idx, gate_idx, indication_idx, stage_pivot_idx, plan_len, log_prob = (
                self._get_action_log_prob(state_tensor, avail_mask, num_indications, current_stage)
            )

            action = self._build_strategy_action(
                action_idx, gate_idx, indication_idx, stage_pivot_idx, plan_len,
                features, available, docs, current_stage,
                indication_names, state.current_indication,
            )

            transition, new_docs = env.step(state, action)

            reward = self._compute_reward(transition.reward, features, action_idx)

            steps.append(RolloutStep(
                state=features,
                action_idx=action_idx,
                gate_idx=gate_idx,
                indication_idx=indication_idx,
                stage_pivot_idx=stage_pivot_idx,
                plan_len=plan_len,
                reward=reward,
                done=transition.done,
                log_prob=log_prob,
                value=value,
                available=available,
            ))

            total_reward += reward
            state = transition.next_state
            available_docs = new_docs

        return steps, total_reward

    def update(self, rollout_steps: list[RolloutStep]) -> float:
        """Run PPO update on collected rollout data. Returns average policy loss."""
        if not rollout_steps:
            return 0.0

        # Compute GAE
        rewards = [s.reward for s in rollout_steps]
        values = [s.value for s in rollout_steps]
        dones = [s.done for s in rollout_steps]
        advantages, returns = self._compute_gae(rewards, values, dones)

        # Convert to tensors
        states = torch.tensor(np.array([s.state for s in rollout_steps]), dtype=torch.float32)
        actions = torch.tensor([s.action_idx for s in rollout_steps], dtype=torch.long)
        gates = torch.tensor([s.gate_idx for s in rollout_steps], dtype=torch.long)
        indications = torch.tensor([s.indication_idx for s in rollout_steps], dtype=torch.long)
        stage_pivots = torch.tensor([s.stage_pivot_idx for s in rollout_steps], dtype=torch.long)
        plans = torch.tensor([float(s.plan_len) for s in rollout_steps], dtype=torch.float32)
        old_log_probs = torch.tensor([s.log_prob for s in rollout_steps], dtype=torch.float32)
        adv_tensor = torch.tensor(advantages, dtype=torch.float32)
        ret_tensor = torch.tensor(returns, dtype=torch.float32)

        # Build available masks
        avail_masks = []
        for s in rollout_steps:
            avail_set = set(s.available)
            avail_masks.append([tid in avail_set for tid in ALL_TEMPLATE_IDS])
        avail_masks_tensor = torch.tensor(avail_masks, dtype=torch.bool)

        # Normalize advantages
        if len(adv_tensor) > 1:
            adv_tensor = (adv_tensor - adv_tensor.mean()) / (adv_tensor.std() + 1e-8)

        total_losses = []
        N = len(rollout_steps)

        for _ in range(self.ppo_epochs):
            # Shuffle indices
            indices = torch.randperm(N)
            for start in range(0, N, self.mini_batch_size):
                end = min(start + self.mini_batch_size, N)
                mb_idx = indices[start:end]

                mb_states = states[mb_idx]
                mb_actions = actions[mb_idx]
                mb_gates = gates[mb_idx]
                mb_ind = indications[mb_idx]
                mb_sp = stage_pivots[mb_idx]
                mb_plans = plans[mb_idx]
                mb_old_lp = old_log_probs[mb_idx]
                mb_adv = adv_tensor[mb_idx]
                mb_ret = ret_tensor[mb_idx]
                mb_avail = avail_masks_tensor[mb_idx]

                # Actor forward
                template_logits, gate_logits, plan_pred, ind_logits, sp_logits = self.actor(mb_states)

                # Mask unavailable actions
                template_logits = template_logits.clone()
                template_logits[~mb_avail] = float("-inf")

                # New log probs
                action_probs = F.softmax(template_logits, dim=-1)
                dist = torch.distributions.Categorical(action_probs)
                new_log_probs = dist.log_prob(mb_actions)
                entropy = dist.entropy().mean()

                # Clipped surrogate objective
                ratio = torch.exp(new_log_probs - mb_old_lp)
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * mb_adv
                policy_loss = -torch.min(surr1, surr2).mean()

                # Auxiliary losses
                gate_loss = F.cross_entropy(gate_logits, mb_gates)
                ind_loss = F.cross_entropy(ind_logits, mb_ind)
                sp_loss = F.cross_entropy(sp_logits, mb_sp)
                plan_loss = F.mse_loss(plan_pred, mb_plans)

                actor_loss = (
                    policy_loss
                    - self.entropy_coef * entropy
                    + self.lambda_gate * gate_loss
                    + self.lambda_indication * ind_loss
                    + 0.3 * sp_loss
                    + self.lambda_plan * plan_loss
                )

                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
                self.actor_optimizer.step()

                # Critic update
                v_pred = self.critic(mb_states)
                critic_loss = F.mse_loss(v_pred, mb_ret)

                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
                self.critic_optimizer.step()

                total_losses.append(actor_loss.item())

        return sum(total_losses) / max(len(total_losses), 1)

    def train(
        self,
        products: list[tuple[ProductHidden, ProductBrief]],
        episodes: int = 500,
        rollouts_per_update: int = 4,
        log_interval: int = 50,
    ) -> list[dict[str, float]]:
        """Main training loop: collect rollouts, then PPO update.

        Args:
            products: List of (hidden, brief) tuples.
            episodes: Total number of episodes.
            rollouts_per_update: Episodes to collect before each PPO update.
            log_interval: How often to log progress.

        Returns:
            Training history (list of dicts with episode stats).
        """
        self.history = []
        rng = Random(self.seed)
        n_products = len(products)

        all_steps: list[RolloutStep] = []

        for ep in range(episodes):
            prod_idx = rng.randint(0, n_products - 1)
            hidden, brief = products[prod_idx]
            ep_seed = self.seed + ep * 1000 + prod_idx

            steps, ep_reward = self.collect_rollout(hidden, brief, ep_seed)
            all_steps.extend(steps)

            avg_loss = 0.0
            # Update every rollouts_per_update episodes
            if (ep + 1) % rollouts_per_update == 0 and all_steps:
                avg_loss = self.update(all_steps)
                all_steps = []

            self.history.append({
                "episode": ep,
                "reward": ep_reward,
                "loss": avg_loss,
            })

            if (ep + 1) % log_interval == 0:
                recent = self.history[-log_interval:]
                avg_reward = sum(h["reward"] for h in recent) / len(recent)
                avg_l = sum(h["loss"] for h in recent) / len(recent)
                logger.info(
                    f"PPO ep {ep+1}/{episodes} | "
                    f"avg_reward={avg_reward:.4f} | avg_loss={avg_l:.4f}"
                )

        # Final update with remaining steps
        if all_steps:
            self.update(all_steps)

        return self.history

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.actor.state_dict(), path)
        logger.info(f"PPO model saved to {path}")

    def load(self, path: str | Path) -> None:
        self.actor.load_state_dict(torch.load(path, weights_only=True))
        self.actor.eval()
