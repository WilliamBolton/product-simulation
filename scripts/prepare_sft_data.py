#!/usr/bin/env python3
"""Prepare SFT training data from optimal/informed_greedy trajectories.

Converts trajectory transitions into chat-format JSONL for fine-tuning:
- Input: strategy prompt (same as LLM policy)
- Target: full StrategyAction JSON

Usage:
    uv run python scripts/prepare_sft_data.py
    uv run python scripts/prepare_sft_data.py --source optimal --val-frac 0.1
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from random import Random

from productsim.paths import TRAJECTORIES_DIR
from productsim.policies.llm_policy import build_strategy_prompt
from productsim.schemas.state import Trajectory
from productsim.sim.environment import Environment
from productsim.sim.evidence_generator import generate_evidence_docs
from productsim.schemas.state import Outcome
from productsim.schemas.evidence import Doc

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("sft_data")


def _action_to_json(action, state) -> str:
    """Convert a StrategyAction to the JSON format the model should output."""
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
        }
        if gd.pivot_target_indication:
            gate_dict["pivot_target_indication"] = gd.pivot_target_indication
        else:
            gate_dict["pivot_target_indication"] = None
        if gd.pivot_target_stage is not None:
            gate_dict["pivot_target_stage"] = gd.pivot_target_stage
        else:
            gate_dict["pivot_target_stage"] = None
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
    trajectories_dir: Path = TRAJECTORIES_DIR,
    out_dir: Path | None = None,
) -> tuple[int, int]:
    """Prepare SFT training data from trajectories.

    Returns (n_train, n_val).
    """
    if source_policies is None:
        source_policies = {"informed_greedy", "optimal"}

    if out_dir is None:
        out_dir = Path("data/sft")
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
            target = _action_to_json(action, state)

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


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Prepare SFT training data")
    parser.add_argument("--source", default="informed_greedy,optimal", help="Source policies (comma-separated). Use 'all' for every policy.")
    parser.add_argument("--val-frac", type=float, default=0.1, help="Validation fraction")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="data/sft", help="Output directory")
    args = parser.parse_args()

    source = {s.strip() for s in args.source.split(",")}
    prepare_sft_data(source_policies=source, val_frac=args.val_frac, seed=args.seed, out_dir=Path(args.out))
