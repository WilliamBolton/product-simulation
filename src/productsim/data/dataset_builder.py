"""Convert trajectories into training datasets for BC, preference, offline RL, and IRL."""

from __future__ import annotations

import json
import logging
import os
import time
from random import Random

from productsim.schemas.state import Trajectory
from productsim.schemas.training import BCExample, OfflineRLTransition, PreferencePair
from productsim.training.features import featurize_state

logger = logging.getLogger("productsim")

# Gate decision mapping
_GATE_DECISION_MAP = {"go": 0, "no_go": 1, "pivot": 2}


def _get_stage_pivot_target(transition) -> int:
    """Get the target stage for pivot decisions.

    - Pivot with pivot_target_stage set: that value (clamped to [1, 4])
    - Pivot without target: max(1, current_stage - 1)
    - Non-pivot: current_stage (no regression)
    - Never returns 0 — stage 0 is indication-independent
    """
    gd = transition.action.gate_decision
    current_stage = transition.state.program_tree.current_stage

    if gd and gd.decision == "pivot":
        if gd.pivot_target_stage is not None:
            return max(1, min(4, gd.pivot_target_stage))
        return max(1, current_stage - 1)

    # For go/no_go: stay at current stage (or 1 if at stage 0)
    return max(1, current_stage)


def _get_indication_target_index(transition, indication_names: list[str]) -> int:
    """Get the target indication index for this transition.

    For pivot with pivot_target_indication: index of target indication.
    For all other cases: index of current indication (stay put).
    """
    current_ind = transition.state.current_indication
    current_idx = 0
    if current_ind and current_ind in indication_names:
        current_idx = indication_names.index(current_ind)

    gd = transition.action.gate_decision
    if gd and gd.decision == "pivot" and gd.pivot_target_indication:
        target = gd.pivot_target_indication
        if target in indication_names:
            return indication_names.index(target)

    return current_idx


def build_bc_dataset(
    trajectories: list[Trajectory],
    source_policies: set[str] | None = None,
) -> list[BCExample]:
    """Build behavior cloning dataset from trajectories (multi-head).

    By default uses informed_greedy, heuristic, and optimal trajectories.
    """
    if source_policies is None:
        source_policies = {"informed_greedy", "heuristic", "optimal"}

    examples: list[BCExample] = []
    for traj in trajectories:
        if traj.policy_name not in source_policies:
            continue

        # Get indication names for this trajectory
        indication_names: list[str] = []
        if traj.transitions:
            indication_names = traj.transitions[0].state.brief.indication_names

        for transition in traj.transitions:
            from productsim.sim.action_registry import template_to_index

            features = featurize_state(transition.state)
            template_id = transition.action.current_step.template_id
            action_idx = template_to_index(template_id)

            # Gate decision
            gate_idx = 0  # default: go
            if transition.action.gate_decision is not None:
                gate_idx = _GATE_DECISION_MAP.get(
                    transition.action.gate_decision.decision, 0
                )

            # Indication target
            ind_target = _get_indication_target_index(transition, indication_names)

            # Stage pivot target
            stage_pivot = _get_stage_pivot_target(transition)

            # Future plan length
            future_len = min(len(transition.action.future_plan), 3)

            examples.append(BCExample(
                state_features=features.tolist(),
                action_index=action_idx,
                gate_decision_index=gate_idx,
                indication_target_index=ind_target,
                stage_pivot_target=stage_pivot,
                future_plan_length=future_len,
                policy_name=traj.policy_name,
                trajectory_id=traj.trajectory_id,
                step=transition.state.step,
            ))

    logger.info(f"Built BC dataset: {len(examples)} examples")
    return examples


def build_preference_pairs(
    trajectories: list[Trajectory],
    seed: int = 42,
) -> list[PreferencePair]:
    """Build pairwise preferences by comparing informed_greedy vs other actions."""
    from productsim.sim.action_registry import template_to_index

    rng = Random(seed)

    by_product: dict[str, list[Trajectory]] = {}
    for traj in trajectories:
        by_product.setdefault(traj.product_id, []).append(traj)

    pairs: list[PreferencePair] = []

    # Gate decision mapping for preference pairs (0=none, 1=go, 2=no_go, 3=pivot)
    _pref_gate_map = {"go": 1, "no_go": 2, "pivot": 3}

    def _extract_gate(trans):
        if trans.action.gate_decision is not None:
            return _pref_gate_map.get(trans.action.gate_decision.decision, 0)
        return 0

    for product_id, trajs in by_product.items():
        greedy_trajs = [t for t in trajs if t.policy_name == "informed_greedy"]
        other_trajs = [t for t in trajs if t.policy_name != "informed_greedy"]

        if not greedy_trajs or not other_trajs:
            continue

        greedy_traj = greedy_trajs[0]
        other_traj = rng.choice(other_trajs)

        # Get indication names
        indication_names: list[str] = []
        if greedy_traj.transitions:
            indication_names = greedy_traj.transitions[0].state.brief.indication_names

        max_steps = min(len(greedy_traj.transitions), len(other_traj.transitions))
        for step_idx in range(max_steps):
            g_trans = greedy_traj.transitions[step_idx]
            n_trans = other_traj.transitions[step_idx]

            g_tid = g_trans.action.current_step.template_id
            n_tid = n_trans.action.current_step.template_id

            if g_tid == n_tid:
                continue

            features = featurize_state(g_trans.state)
            g_gate = _extract_gate(g_trans)
            n_gate = _extract_gate(n_trans)
            g_ind = _get_indication_target_index(g_trans, indication_names)
            n_ind = _get_indication_target_index(n_trans, indication_names)
            g_stage_pivot = _get_stage_pivot_target(g_trans)
            n_stage_pivot = _get_stage_pivot_target(n_trans)

            if g_trans.reward >= n_trans.reward:
                w_idx = template_to_index(g_tid)
                l_idx = template_to_index(n_tid)
                w_reward = g_trans.reward
                l_reward = n_trans.reward
                w_traj_id = greedy_traj.trajectory_id
                l_traj_id = other_traj.trajectory_id
                w_gate, l_gate = g_gate, n_gate
                w_ind, l_ind = g_ind, n_ind
                w_spivot, l_spivot = g_stage_pivot, n_stage_pivot
            else:
                w_idx = template_to_index(n_tid)
                l_idx = template_to_index(g_tid)
                w_reward = n_trans.reward
                l_reward = g_trans.reward
                w_traj_id = other_traj.trajectory_id
                l_traj_id = greedy_traj.trajectory_id
                w_gate, l_gate = n_gate, g_gate
                w_ind, l_ind = n_ind, g_ind
                w_spivot, l_spivot = n_stage_pivot, g_stage_pivot

            pairs.append(PreferencePair(
                state_features=features.tolist(),
                action_w_index=w_idx,
                action_l_index=l_idx,
                gate_w_index=w_gate,
                gate_l_index=l_gate,
                indication_w_index=w_ind,
                indication_l_index=l_ind,
                stage_pivot_w=w_spivot,
                stage_pivot_l=l_spivot,
                reward_w=w_reward,
                reward_l=l_reward,
                trajectory_id_w=w_traj_id,
                trajectory_id_l=l_traj_id,
            ))

    logger.info(f"Built preference dataset: {len(pairs)} pairs")
    return pairs


def build_offline_rl_dataset(
    trajectories: list[Trajectory],
) -> list[OfflineRLTransition]:
    """Build offline RL dataset from all trajectories."""
    from productsim.sim.action_registry import template_to_index

    transitions: list[OfflineRLTransition] = []

    for traj in trajectories:
        # Get indication names for this trajectory
        indication_names: list[str] = []
        if traj.transitions:
            indication_names = traj.transitions[0].state.brief.indication_names

        for trans in traj.transitions:
            state_features = featurize_state(trans.state)
            next_state_features = featurize_state(trans.next_state)
            template_id = trans.action.current_step.template_id
            action_idx = template_to_index(template_id)

            # Gate decision
            gate_idx = 0
            if trans.action.gate_decision is not None:
                gate_idx = _GATE_DECISION_MAP.get(
                    trans.action.gate_decision.decision, 0
                )

            # Indication target
            ind_target = _get_indication_target_index(trans, indication_names)

            # Stage pivot target
            stage_pivot = _get_stage_pivot_target(trans)

            # Future plan length
            future_len = min(len(trans.action.future_plan), 3)

            transitions.append(OfflineRLTransition(
                state_features=state_features.tolist(),
                action_index=action_idx,
                reward=trans.reward,
                next_state_features=next_state_features.tolist(),
                done=trans.done,
                trajectory_id=traj.trajectory_id,
                step=trans.state.step,
                gate_decision_index=gate_idx,
                indication_target_index=ind_target,
                stage_pivot_target=stage_pivot,
                future_plan_length=future_len,
            ))

    logger.info(f"Built offline RL dataset: {len(transitions)} transitions")
    return transitions


def build_llm_preference_pairs(
    trajectories: list[Trajectory],
    model: str = "gpt-4o-mini",
    max_pairs: int = 500,
    seed: int = 42,
) -> list[PreferencePair]:
    """Build preference pairs using LLM judgment instead of reward comparison.

    Groups trajectories by product_id, pairs different policies on the same
    product, and asks an LLM which action represents better strategy.

    Requires OPENAI_API_KEY in environment.
    """
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("OpenAI package required. Install with: pip install 'productsim[llm]'")

    from productsim.sim.action_registry import template_to_index, TEMPLATE_REGISTRY

    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    rng = Random(seed)

    by_product: dict[str, list[Trajectory]] = {}
    for traj in trajectories:
        by_product.setdefault(traj.product_id, []).append(traj)

    # Gate decision mapping for preference pairs (0=none, 1=go, 2=no_go, 3=pivot)
    _pref_gate_map = {"go": 1, "no_go": 2, "pivot": 3}

    def _extract_gate(trans):
        if trans.action.gate_decision is not None:
            return _pref_gate_map.get(trans.action.gate_decision.decision, 0)
        return 0

    # Collect candidate step pairs
    candidate_pairs: list[tuple] = []
    for product_id, trajs in by_product.items():
        if len(trajs) < 2:
            continue

        # All unique policy pairs
        for i in range(len(trajs)):
            for j in range(i + 1, len(trajs)):
                traj_a, traj_b = trajs[i], trajs[j]
                max_steps = min(len(traj_a.transitions), len(traj_b.transitions))
                for step_idx in range(max_steps):
                    t_a = traj_a.transitions[step_idx]
                    t_b = traj_b.transitions[step_idx]
                    if t_a.action.current_step.template_id != t_b.action.current_step.template_id:
                        candidate_pairs.append((traj_a, traj_b, step_idx))

    # Shuffle and limit
    rng.shuffle(candidate_pairs)
    candidate_pairs = candidate_pairs[:max_pairs]

    if not candidate_pairs:
        logger.warning("No candidate pairs for LLM labeling")
        return []

    logger.info(f"LLM preference labeling: {len(candidate_pairs)} pairs with model={model}")

    pairs: list[PreferencePair] = []
    for pair_idx, (traj_a, traj_b, step_idx) in enumerate(candidate_pairs):
        t_a = traj_a.transitions[step_idx]
        t_b = traj_b.transitions[step_idx]

        indication_names = t_a.state.brief.indication_names if t_a.state.brief.indication_names else []

        # Build comparison prompt
        state = t_a.state
        tmpl_a = TEMPLATE_REGISTRY.get(t_a.action.current_step.template_id)
        tmpl_b = TEMPLATE_REGISTRY.get(t_b.action.current_step.template_id)

        gate_a = t_a.action.gate_decision.decision if t_a.action.gate_decision else "none"
        gate_b = t_b.action.gate_decision.decision if t_b.action.gate_decision else "none"

        prompt = f"""Compare two actions taken at the same state in a product development simulation.

State:
- Product: {state.brief.name} ({state.brief.category})
- Stage: {state.program_tree.current_stage}/4, Quarter: {state.current_quarter}/{state.brief.quarter_limit}
- Budget remaining: {state.budget_remaining / max(state.brief.budget_limit, 1):.0%}
- Conversion: {state.current_kpis.get('conversion_rate', 0):.3f}, Churn: {state.current_kpis.get('churn_rate', 0):.3f}
- Revenue: ${state.current_kpis.get('revenue', 0):,.0f}, Profit: ${state.current_kpis.get('profit', 0):,.0f}
- Indication: {state.current_indication or 'none (stage 0)'}

Action A ({traj_a.policy_name}):
- Template: {t_a.action.current_step.template_id}{f' ({tmpl_a.description})' if tmpl_a else ''}
- Gate: {gate_a}
- Rationale: {t_a.action.current_step.rationale}

Action B ({traj_b.policy_name}):
- Template: {t_b.action.current_step.template_id}{f' ({tmpl_b.description})' if tmpl_b else ''}
- Gate: {gate_b}
- Rationale: {t_b.action.current_step.rationale}

Which action represents better product strategy? Consider:
1. Stage-appropriateness (is this the right action for this stage?)
2. Resource efficiency (budget and time management)
3. Strategic coherence (does the gate decision make sense?)
4. Risk management (appropriate caution vs. aggression)

Respond with JSON only: {{"winner": "A" or "B", "reason": "brief explanation"}}"""

        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "You are a product strategy expert. Output valid JSON only."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                response_format={"type": "json_object"},
                max_completion_tokens=150,
            )
            result = json.loads(response.choices[0].message.content or "{}")
            winner = result.get("winner", "A")
        except Exception as e:
            logger.warning(f"LLM call failed for pair {pair_idx}: {e}")
            # Fall back to reward comparison
            winner = "A" if t_a.reward >= t_b.reward else "B"
            time.sleep(0.5)

        # Build PreferencePair based on winner
        features = featurize_state(t_a.state)
        g_a = _extract_gate(t_a)
        g_b = _extract_gate(t_b)
        ind_a = _get_indication_target_index(t_a, indication_names)
        ind_b = _get_indication_target_index(t_b, indication_names)
        sp_a = _get_stage_pivot_target(t_a)
        sp_b = _get_stage_pivot_target(t_b)

        if winner == "A":
            w_trans, l_trans = t_a, t_b
            w_traj, l_traj = traj_a, traj_b
            w_gate, l_gate = g_a, g_b
            w_ind, l_ind = ind_a, ind_b
            w_sp, l_sp = sp_a, sp_b
        else:
            w_trans, l_trans = t_b, t_a
            w_traj, l_traj = traj_b, traj_a
            w_gate, l_gate = g_b, g_a
            w_ind, l_ind = ind_b, ind_a
            w_sp, l_sp = sp_b, sp_a

        pairs.append(PreferencePair(
            state_features=features.tolist(),
            action_w_index=template_to_index(w_trans.action.current_step.template_id),
            action_l_index=template_to_index(l_trans.action.current_step.template_id),
            gate_w_index=w_gate,
            gate_l_index=l_gate,
            indication_w_index=w_ind,
            indication_l_index=l_ind,
            stage_pivot_w=w_sp,
            stage_pivot_l=l_sp,
            reward_w=w_trans.reward,
            reward_l=l_trans.reward,
            trajectory_id_w=w_traj.trajectory_id,
            trajectory_id_l=l_traj.trajectory_id,
        ))

        if (pair_idx + 1) % 50 == 0:
            logger.info(f"LLM preferences: {pair_idx + 1}/{len(candidate_pairs)} pairs labeled")

    logger.info(f"Built LLM preference dataset: {len(pairs)} pairs")
    return pairs


def build_irl_dataset(
    trajectories: list[Trajectory],
    irl_reward_model: "IRLRewardModel",  # noqa: F821 — lazy import avoids circular
) -> list[OfflineRLTransition]:
    """Relabel trajectory rewards using an IRL-learned reward model.

    For each transition, replaces the hand-coded reward with r_θ(s, a)
    from the IRL model. Returns OfflineRLTransition objects that can be
    fed directly to AWAC, IQL, or CQL trainers.
    """
    import torch
    import torch.nn.functional as F
    from productsim.sim.action_registry import NUM_ACTIONS, template_to_index

    transitions: list[OfflineRLTransition] = []

    # Collect all (state, action) pairs for batch IRL scoring
    all_states: list[list[float]] = []
    all_actions: list[int] = []
    all_meta: list[dict] = []  # store metadata for reconstruction

    for traj in trajectories:
        indication_names: list[str] = []
        if traj.transitions:
            indication_names = traj.transitions[0].state.brief.indication_names

        for trans in traj.transitions:
            state_features = featurize_state(trans.state)
            next_state_features = featurize_state(trans.next_state)
            template_id = trans.action.current_step.template_id
            action_idx = template_to_index(template_id)

            gate_idx = 0
            if trans.action.gate_decision is not None:
                gate_idx = _GATE_DECISION_MAP.get(
                    trans.action.gate_decision.decision, 0
                )

            ind_target = _get_indication_target_index(trans, indication_names)
            stage_pivot = _get_stage_pivot_target(trans)
            future_len = min(len(trans.action.future_plan), 3)

            all_states.append(state_features.tolist())
            all_actions.append(action_idx)
            all_meta.append({
                "next_state_features": next_state_features.tolist(),
                "done": trans.done,
                "trajectory_id": traj.trajectory_id,
                "step": trans.state.step,
                "gate_decision_index": gate_idx,
                "indication_target_index": ind_target,
                "stage_pivot_target": stage_pivot,
                "future_plan_length": future_len,
            })

    if not all_states:
        logger.warning("No transitions to relabel for IRL dataset")
        return []

    # Batch compute IRL rewards
    s_tensor = torch.tensor(all_states, dtype=torch.float32)
    a_onehot = F.one_hot(
        torch.tensor(all_actions, dtype=torch.long), NUM_ACTIONS
    ).float()

    irl_reward_model.eval()
    with torch.no_grad():
        raw_rewards = irl_reward_model(s_tensor, a_onehot).squeeze(-1)

    # Normalize IRL rewards to match hand-coded reward scale (~0 mean, ~0.1 std).
    # Raw IRL rewards are unbounded and can be much larger, causing Q-value
    # divergence in CQL/IQL. We z-score then rescale to a reasonable range.
    mean_r = raw_rewards.mean().item()
    std_r = raw_rewards.std().item()
    if std_r > 1e-8:
        normalized = (raw_rewards - mean_r) / std_r * 0.1  # target std ~ 0.1
    else:
        normalized = raw_rewards - mean_r
    irl_rewards = normalized.tolist()

    logger.info(
        f"IRL rewards: raw range [{raw_rewards.min().item():.3f}, {raw_rewards.max().item():.3f}], "
        f"normalized range [{min(irl_rewards):.3f}, {max(irl_rewards):.3f}]"
    )

    # Build OfflineRLTransition with IRL rewards
    for i, meta in enumerate(all_meta):
        transitions.append(OfflineRLTransition(
            state_features=all_states[i],
            action_index=all_actions[i],
            reward=irl_rewards[i],
            next_state_features=meta["next_state_features"],
            done=meta["done"],
            trajectory_id=meta["trajectory_id"],
            step=meta["step"],
            gate_decision_index=meta["gate_decision_index"],
            indication_target_index=meta["indication_target_index"],
            stage_pivot_target=meta["stage_pivot_target"],
            future_plan_length=meta["future_plan_length"],
        ))

    logger.info(f"Built IRL-relabeled dataset: {len(transitions)} transitions")
    return transitions


def _action_to_sft_json(action, state) -> str:
    """Convert a StrategyAction to the JSON format the SFT model should output."""
    result: dict = {
        "current_step": {
            "template_id": action.current_step.template_id,
            "rationale": action.current_step.rationale,
        }
    }

    if action.gate_decision:
        gd = action.gate_decision
        gate_dict: dict = {
            "gate_id": gd.gate_id,
            "decision": gd.decision,
            "rationale": gd.rationale,
            "pivot_target_indication": gd.pivot_target_indication,
            "pivot_target_stage": gd.pivot_target_stage,
        }
        result["gate_decision"] = gate_dict
    else:
        result["gate_decision"] = None

    result["future_plan"] = [
        {
            "template_id": fp.template_id,
            "rationale": fp.rationale,
            "conditions": fp.conditions,
        }
        for fp in action.future_plan
    ]

    result["stop_conditions"] = [
        {
            "metric": sc.metric,
            "operator": sc.operator,
            "threshold": sc.threshold,
            "action_if_triggered": sc.action_if_triggered,
        }
        for sc in action.stop_conditions
    ]

    return json.dumps(result, indent=2)


def prepare_sft_data(
    source_policies: set[str] | None = None,
    val_frac: float = 0.1,
    seed: int = 42,
    trajectories_dir: "Path | None" = None,
    out_dir: "Path | None" = None,
) -> tuple[int, int]:
    """Prepare SFT training data from trajectories (chat-format JSONL).

    Returns (n_train, n_val).
    """
    from pathlib import Path

    from productsim.paths import TRAJECTORIES_DIR
    from productsim.policies.llm_policy import build_strategy_prompt
    from productsim.schemas.evidence import Doc
    from productsim.schemas.state import Trajectory

    if source_policies is None:
        source_policies = {"informed_greedy", "optimal"}

    if trajectories_dir is None:
        trajectories_dir = TRAJECTORIES_DIR
    trajectories_dir = Path(trajectories_dir)

    if out_dir is None:
        out_dir = Path("data/sft")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = Random(seed)

    # Load trajectories
    all_trajs: list[Trajectory] = []
    for fname in ["trajectories.jsonl", "optimal_trajectories.jsonl"]:
        path = trajectories_dir / fname
        if path.exists():
            for line in path.read_text().strip().split("\n"):
                if line.strip():
                    all_trajs.append(Trajectory.model_validate_json(line))

    # Filter by source policy ("all" means no filtering)
    if source_policies == {"all"}:
        trajs = all_trajs
    else:
        trajs = [t for t in all_trajs if t.policy_name in source_policies]
    if not trajs:
        logger.warning(f"No trajectories from {source_policies}, using all {len(all_trajs)}")
        trajs = all_trajs

    logger.info(f"Processing {len(trajs)} trajectories from policies: {set(t.policy_name for t in trajs)}")

    # Convert each transition to a chat example
    examples: list[dict] = []
    for traj in trajs:
        docs_store = traj.docs_store

        for trans in traj.transitions:
            state = trans.state
            action = trans.action

            # Reconstruct available docs
            available_docs: list[Doc] = []
            for doc_id in state.docs_available:
                if doc_id in docs_store:
                    available_docs.append(Doc.model_validate(docs_store[doc_id]))

            # Build prompt and target
            prompt = build_strategy_prompt(state, available_docs)
            target = _action_to_sft_json(action, state)

            examples.append({
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a product strategy expert. Output valid JSON only, no markdown or explanation.",
                    },
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": target},
                ]
            })

    # Shuffle and split
    rng.shuffle(examples)
    n_val = max(1, int(len(examples) * val_frac))
    val_examples = examples[:n_val]
    train_examples = examples[n_val:]

    # Write
    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"
    with open(train_path, "w") as f:
        for ex in train_examples:
            f.write(json.dumps(ex) + "\n")
    with open(val_path, "w") as f:
        for ex in val_examples:
            f.write(json.dumps(ex) + "\n")

    logger.info(f"SFT data: {len(train_examples)} train, {len(val_examples)} val")
    logger.info(f"  Train: {train_path}")
    logger.info(f"  Val: {val_path}")

    return len(train_examples), len(val_examples)
