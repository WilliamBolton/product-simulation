"""CLI: flat Typer commands for the full pipeline."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Optional

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table


def _elapsed(start: float) -> str:
    """Format elapsed time since `start` as a human-readable string."""
    secs = time.time() - start
    if secs < 60:
        return f"{secs:.1f}s"
    mins = secs / 60
    return f"{mins:.1f}m"

load_dotenv()  # Load .env file (e.g. OPENAI_API_KEY)

from productsim.logging_config import setup_logging
from productsim.paths import (
    METRICS_DIR,
    MODELS_DIR,
    PRODUCTS_DIR,
    TRAJECTORIES_DIR,
    ensure_dirs,
)

app = typer.Typer(
    name="sim",
    help="ProductExperimentSim: Sequential decision environment for product A/B testing",
    no_args_is_help=True,
)
console = Console()


# ---------------------------------------------------------------------------
# generate-products
# ---------------------------------------------------------------------------
@app.command()
def generate_products(
    n: int = typer.Option(200, "--n", help="Number of products to generate"),
    seed: int = typer.Option(0, help="Base random seed"),
    out: Path = typer.Option(PRODUCTS_DIR, help="Output directory"),
) -> None:
    """Generate synthetic products with hidden latent params and visible briefs."""
    setup_logging()
    ensure_dirs()

    from productsim.sim.product_generator import generate_products as gen

    products = gen(n, base_seed=seed)
    out.mkdir(parents=True, exist_ok=True)

    hidden_path = out / "hidden.jsonl"
    brief_path = out / "briefs.jsonl"

    with open(hidden_path, "w") as fh, open(brief_path, "w") as fb:
        for hidden, brief in products:
            fh.write(hidden.model_dump_json() + "\n")
            fb.write(brief.model_dump_json() + "\n")

    console.print(f"[green]Generated {n} products[/green]")
    console.print(f"  Hidden: {hidden_path}")
    console.print(f"  Briefs: {brief_path}")


# ---------------------------------------------------------------------------
# generate-trajectories
# ---------------------------------------------------------------------------
@app.command()
def generate_trajectories(
    policy: str = typer.Option("all", help="Policy: random, heuristic, informed_greedy, mixed, llm, optimal, or all (excludes llm and optimal)"),
    n: Optional[int] = typer.Option(None, "--n", help="Limit number of products (useful for LLM)"),
    train_split: float = typer.Option(0.8, help="Fraction of products for training"),
    seed: int = typer.Option(0, help="Random seed"),
    products_dir: Path = typer.Option(PRODUCTS_DIR, "--products", help="Products directory"),
    out: Path = typer.Option(TRAJECTORIES_DIR, help="Output directory"),
) -> None:
    """Generate trajectories by rolling out policies on products."""
    setup_logging()
    ensure_dirs()

    from productsim.schemas.product import ProductBrief, ProductHidden
    from productsim.schemas.state import Trajectory
    from productsim.data.trajectory_generator import generate_trajectories as gen_traj
    from productsim.policies.random_policy import RandomPolicy
    from productsim.policies.heuristic_policy import HeuristicPolicy
    from productsim.policies.informed_greedy_policy import InformedGreedyPolicy
    from productsim.policies.mixed_policy import MixedPolicy

    # Load products
    hidden_path = products_dir / "hidden.jsonl"
    brief_path = products_dir / "briefs.jsonl"

    if not hidden_path.exists() or not brief_path.exists():
        console.print("[red]Products not found. Run generate-products first.[/red]")
        raise typer.Exit(1)

    hiddens = [ProductHidden.model_validate_json(line) for line in hidden_path.read_text().strip().split("\n")]
    briefs = [ProductBrief.model_validate_json(line) for line in brief_path.read_text().strip().split("\n")]
    products = list(zip(hiddens, briefs))

    # Split
    split_idx = int(len(products) * train_split)
    train_products = products[:split_idx]
    test_products = products[split_idx:]

    # Save test product IDs for later
    out.mkdir(parents=True, exist_ok=True)
    test_ids = [b.product_id for _, b in test_products]
    (out / "test_product_ids.json").write_text(json.dumps(test_ids, indent=2))

    # Build policy list
    policy_map = {
        "random": RandomPolicy(),
        "heuristic": HeuristicPolicy(),
        "informed_greedy": InformedGreedyPolicy(),
        "mixed": MixedPolicy(),
    }

    if policy == "llm":
        try:
            from productsim.policies.llm_policy import LLMPolicy
            policies = [LLMPolicy()]
        except ImportError:
            console.print(r"[red]OpenAI not installed. Run: uv pip install 'productsim\[llm]'[/red]")
            raise typer.Exit(1)
    elif policy == "optimal":
        from productsim.policies.optimal_policy import OptimalPolicy
        opt_pol = OptimalPolicy(beam_width=200)
        if n is not None:
            train_products = train_products[:n]
        console.print(f"Generating optimal trajectories for {len(train_products)} train products (beam_width=200)...")
        for h, b in train_products:
            opt_pol.precompute(h, b, seed=seed)
        policies = [opt_pol]
    elif policy == "all":
        policies = list(policy_map.values())
    elif policy in policy_map:
        policies = [policy_map[policy]]
    else:
        console.print(f"[red]Unknown policy: {policy}[/red]")
        raise typer.Exit(1)

    if n is not None and policy != "optimal":
        train_products = train_products[:n]

    console.print(f"Generating trajectories for {len(train_products)} train products with {[p.name for p in policies]}")

    trajectories = gen_traj(train_products, policies, episodes_per_product=1, base_seed=seed)

    # Optimal trajectories go to a separate file (used by train-all for bc_optimal)
    if policy == "optimal":
        traj_path = out / "optimal_trajectories.jsonl"
        with open(traj_path, "w") as f:
            for traj in trajectories:
                f.write(traj.model_dump_json() + "\n")
        console.print(f"[green]Generated {len(trajectories)} optimal trajectories[/green]")
    else:
        traj_path = out / "trajectories.jsonl"
        # Append when adding a single policy to existing data (e.g. --policy llm)
        if policy not in ("all",) and traj_path.exists():
            existing_lines = traj_path.read_text().strip().split("\n")
            policy_names = {p.name for p in policies}
            kept = [line for line in existing_lines if line.strip() and Trajectory.model_validate_json(line).policy_name not in policy_names]
            with open(traj_path, "w") as f:
                for line in kept:
                    f.write(line + "\n")
                for traj in trajectories:
                    f.write(traj.model_dump_json() + "\n")
            console.print(f"[green]Appended {len(trajectories)} trajectories (kept {len(kept)} existing)[/green]")
        else:
            with open(traj_path, "w") as f:
                for traj in trajectories:
                    f.write(traj.model_dump_json() + "\n")
            console.print(f"[green]Generated {len(trajectories)} trajectories[/green]")

    console.print(f"  Output: {traj_path}")


# ---------------------------------------------------------------------------
# verify-run
# ---------------------------------------------------------------------------
@app.command()
def verify_run(
    trajectories_dir: Path = typer.Option(TRAJECTORIES_DIR, "--trajectories", help="Trajectories directory"),
    out: Path = typer.Option(METRICS_DIR / "verification.json", help="Output report path"),
) -> None:
    """Verify grounding and rule compliance of trajectories."""
    setup_logging()
    ensure_dirs()

    from productsim.schemas.state import Trajectory
    from productsim.verifier import verify_step
    from productsim.schemas.evidence import Doc

    traj_path = trajectories_dir / "trajectories.jsonl"
    if not traj_path.exists():
        console.print("[red]Trajectories not found. Run generate-trajectories first.[/red]")
        raise typer.Exit(1)

    trajectories = [
        Trajectory.model_validate_json(line)
        for line in traj_path.read_text().strip().split("\n")
    ]

    total_steps = 0
    total_valid = 0
    total_grounding_errors = 0
    total_rule_violations = 0

    for traj in trajectories:
        # Reconstruct docs from trajectory store
        docs_map: dict[str, Doc] = {}
        for doc_id, doc_data in traj.docs_store.items():
            docs_map[doc_id] = Doc.model_validate(doc_data)

        for trans in traj.transitions:
            total_steps += 1
            result = verify_step(trans.state, trans.action, docs_map)
            if result.is_valid:
                total_valid += 1
            total_grounding_errors += len(result.grounding_errors)
            total_rule_violations += len(result.rule_violations)

    report = {
        "total_steps": total_steps,
        "valid_steps": total_valid,
        "pass_rate": round(total_valid / max(total_steps, 1), 4),
        "total_grounding_errors": total_grounding_errors,
        "total_rule_violations": total_rule_violations,
    }

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))

    table = Table(title="Verification Report")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    for k, v in report.items():
        table.add_row(k, str(v))
    console.print(table)


# ---------------------------------------------------------------------------
# train-bc
# ---------------------------------------------------------------------------
@app.command()
def train_bc(
    epochs: int = typer.Option(50, help="Training epochs"),
    lr: float = typer.Option(1e-3, help="Learning rate"),
    batch_size: int = typer.Option(64, help="Batch size"),
    hidden: int = typer.Option(128, help="Hidden layer size"),
    source: str = typer.Option("informed_greedy,heuristic", help="Source policies (comma-separated). Use 'informed_greedy' for greedy-only."),
    seed: int = typer.Option(0, help="Random seed"),
    trajectories_dir: Path = typer.Option(TRAJECTORIES_DIR, "--trajectories", help="Trajectories directory"),
    out: Optional[Path] = typer.Option(None, help="Output model path (default: models/bc.pt or bc_greedy.pt)"),
) -> None:
    """Train behavior cloning model on logged trajectories."""
    setup_logging()
    ensure_dirs()

    source_policies = {s.strip() for s in source.split(",")}

    if out is None:
        if source_policies == {"informed_greedy"}:
            out = MODELS_DIR / "bc_greedy.pt"
        else:
            out = MODELS_DIR / "bc.pt"

    from productsim.schemas.state import Trajectory
    from productsim.data.dataset_builder import build_bc_dataset
    from productsim.training.bc_trainer import BCTrainer

    traj_path = trajectories_dir / "trajectories.jsonl"
    trajectories = [
        Trajectory.model_validate_json(line)
        for line in traj_path.read_text().strip().split("\n")
    ]

    dataset = build_bc_dataset(trajectories, source_policies=source_policies)
    console.print(f"BC dataset: {len(dataset)} examples (sources: {source_policies})")

    trainer = BCTrainer(hidden=hidden, lr=lr, seed=seed)
    history = trainer.train(dataset, epochs=epochs, batch_size=batch_size)
    trainer.save(out)

    # Save training history
    suffix = "_greedy" if source_policies == {"informed_greedy"} else ""
    history_path = out.parent / f"bc{suffix}_history.json"
    history_path.write_text(json.dumps(history))
    console.print(f"[green]BC training complete. Model: {out}[/green]")


# ---------------------------------------------------------------------------
# train-pref
# ---------------------------------------------------------------------------
@app.command()
def generate_llm_preferences(
    max_pairs: int = typer.Option(500, "--max-pairs", help="Maximum number of pairs to label"),
    model: str = typer.Option("gpt-4o-mini", "--model", help="OpenAI model for labeling"),
    seed: int = typer.Option(0, help="Random seed"),
    trajectories_dir: Path = typer.Option(TRAJECTORIES_DIR, "--trajectories", help="Trajectories directory"),
    out: Optional[Path] = typer.Option(None, help="Output path (default: trajectories_dir/llm_preferences.jsonl)"),
) -> None:
    """Generate LLM-labeled preference pairs from trajectories."""
    setup_logging()
    ensure_dirs()

    from productsim.schemas.state import Trajectory
    from productsim.data.dataset_builder import build_llm_preference_pairs

    traj_path = trajectories_dir / "trajectories.jsonl"
    if not traj_path.exists():
        console.print("[red]Trajectories not found. Run generate-trajectories first.[/red]")
        raise typer.Exit(1)

    trajectories = [
        Trajectory.model_validate_json(line)
        for line in traj_path.read_text().strip().split("\n")
    ]

    console.print(f"Generating LLM preferences: up to {max_pairs} pairs using {model}")
    pairs = build_llm_preference_pairs(trajectories, model=model, max_pairs=max_pairs, seed=seed)

    if not pairs:
        console.print("[yellow]No preference pairs generated.[/yellow]")
        raise typer.Exit(1)

    out_path = out or (trajectories_dir / "llm_preferences.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for pair in pairs:
            f.write(pair.model_dump_json() + "\n")

    console.print(f"[green]Generated {len(pairs)} LLM preference pairs[/green]")
    console.print(f"  Output: {out_path}")


@app.command()
def train_pref(
    epochs: int = typer.Option(50, help="Training epochs"),
    lr: float = typer.Option(1e-3, help="Learning rate"),
    batch_size: int = typer.Option(64, help="Batch size"),
    hidden: int = typer.Option(128, help="Hidden layer size"),
    seed: int = typer.Option(0, help="Random seed"),
    llm_prefs: Optional[Path] = typer.Option(None, "--llm-prefs", help="Path to LLM preference pairs to concatenate"),
    trajectories_dir: Path = typer.Option(TRAJECTORIES_DIR, "--trajectories", help="Trajectories directory"),
    out: Path = typer.Option(MODELS_DIR / "pref.pt", help="Output model path"),
) -> None:
    """Train preference model on pairwise comparisons."""
    setup_logging()
    ensure_dirs()

    from productsim.schemas.state import Trajectory
    from productsim.schemas.training import PreferencePair
    from productsim.data.dataset_builder import build_preference_pairs
    from productsim.training.preference_trainer import PreferenceTrainer

    traj_path = trajectories_dir / "trajectories.jsonl"
    trajectories = [
        Trajectory.model_validate_json(line)
        for line in traj_path.read_text().strip().split("\n")
    ]

    dataset = build_preference_pairs(trajectories, seed=seed)

    # Optionally concatenate LLM-labeled preferences
    if llm_prefs and llm_prefs.exists():
        llm_pairs = [
            PreferencePair.model_validate_json(line)
            for line in llm_prefs.read_text().strip().split("\n")
            if line.strip()
        ]
        console.print(f"  Adding {len(llm_pairs)} LLM-labeled preference pairs")
        dataset.extend(llm_pairs)

    if not dataset:
        console.print("[yellow]No preference pairs generated. Need informed_greedy + other policy trajectories.[/yellow]")
        raise typer.Exit(1)

    console.print(f"Preference dataset: {len(dataset)} pairs")

    trainer = PreferenceTrainer(hidden=hidden, lr=lr, seed=seed)
    history = trainer.train(dataset, epochs=epochs, batch_size=batch_size)
    trainer.save(out)

    history_path = out.parent / "pref_history.json"
    history_path.write_text(json.dumps(history))
    console.print(f"[green]Preference training complete. Model: {out}[/green]")


# ---------------------------------------------------------------------------
# train-offline-rl
# ---------------------------------------------------------------------------
@app.command()
def train_offline_rl(
    algo: str = typer.Option("cql", "--algo", help="Algorithm: cql, iql, or awac"),
    epochs: int = typer.Option(50, help="Training epochs"),
    lr: float = typer.Option(1e-3, help="Learning rate"),
    batch_size: int = typer.Option(64, help="Batch size"),
    hidden: int = typer.Option(128, help="Hidden layer size"),
    alpha_cql: float = typer.Option(1.0, help="CQL regularization weight (CQL only)"),
    expectile: float = typer.Option(0.7, help="Expectile for V-network (IQL only)"),
    lambda_gate: float = typer.Option(0.5, "--lambda-gate", help="Gate auxiliary loss weight"),
    lambda_plan: float = typer.Option(0.2, "--lambda-plan", help="Plan auxiliary loss weight"),
    seed: int = typer.Option(0, help="Random seed"),
    trajectories_dir: Path = typer.Option(TRAJECTORIES_DIR, "--trajectories", help="Trajectories directory"),
    out: Optional[Path] = typer.Option(None, help="Output model path (default: models/<algo>.pt)"),
) -> None:
    """Train offline RL (CQL or IQL) on logged transitions."""
    setup_logging()
    ensure_dirs()

    if out is None:
        out = MODELS_DIR / f"{algo}.pt"

    from productsim.schemas.state import Trajectory
    from productsim.data.dataset_builder import build_offline_rl_dataset

    traj_path = trajectories_dir / "trajectories.jsonl"
    trajectories = [
        Trajectory.model_validate_json(line)
        for line in traj_path.read_text().strip().split("\n")
    ]

    dataset = build_offline_rl_dataset(trajectories)
    console.print(f"Offline RL dataset: {len(dataset)} transitions")

    if algo == "cql":
        from productsim.training.offline_rl_trainer import CQLTrainer
        trainer = CQLTrainer(
            hidden=hidden, lr=lr, alpha_cql=alpha_cql,
            lambda_gate=lambda_gate, lambda_plan=lambda_plan, seed=seed,
        )
    elif algo == "iql":
        from productsim.training.iql_trainer import IQLTrainer
        trainer = IQLTrainer(
            hidden=hidden, lr=lr, expectile=expectile,
            lambda_gate=lambda_gate, lambda_plan=lambda_plan, seed=seed,
        )
    elif algo == "awac":
        from productsim.training.awac_trainer import AWACTrainer
        trainer = AWACTrainer(hidden=hidden, lr=lr, seed=seed)
    else:
        console.print(f"[red]Unknown algorithm: {algo}. Use 'cql', 'iql', or 'awac'.[/red]")
        raise typer.Exit(1)

    history = trainer.train(dataset, epochs=epochs, batch_size=batch_size)
    trainer.save(out)

    history_path = out.parent / f"{algo}_history.json"
    history_path.write_text(json.dumps(history))
    console.print(f"[green]{algo.upper()} training complete. Model: {out}[/green]")


# ---------------------------------------------------------------------------
# train-all-offline
# ---------------------------------------------------------------------------
@app.command()
def train_all_offline(
    epochs: int = typer.Option(50, help="Training epochs"),
    lr: float = typer.Option(1e-3, help="Learning rate"),
    batch_size: int = typer.Option(64, help="Batch size"),
    hidden: int = typer.Option(128, help="Hidden layer size"),
    seed: int = typer.Option(0, help="Random seed"),
    trajectories_dir: Path = typer.Option(TRAJECTORIES_DIR, "--trajectories", help="Trajectories directory"),
) -> None:
    """Train all offline models: bc, bc_greedy, bc_optimal, pref, cql, iql, awac, irl (+cql/iql).

    Each offline RL method (CQL, IQL, AWAC) is trained with both hand-coded
    and IRL-relabeled rewards when optimal trajectories are available.
    For online RL, use train-all-online.
    """
    setup_logging()
    ensure_dirs()

    from productsim.schemas.state import Trajectory
    from productsim.data.dataset_builder import (
        build_bc_dataset,
        build_offline_rl_dataset,
        build_preference_pairs,
    )

    traj_path = trajectories_dir / "trajectories.jsonl"
    if not traj_path.exists():
        console.print("[red]Trajectories not found. Run generate-trajectories first.[/red]")
        raise typer.Exit(1)

    trajectories = [
        Trajectory.model_validate_json(line)
        for line in traj_path.read_text().strip().split("\n")
    ]

    # Check for optimal trajectories
    optimal_traj_path = trajectories_dir / "optimal_trajectories.jsonl"
    optimal_trajectories: list[Trajectory] = []
    if optimal_traj_path.exists():
        optimal_trajectories = [
            Trajectory.model_validate_json(line)
            for line in optimal_traj_path.read_text().strip().split("\n")
        ]
        console.print(f"  Found {len(optimal_trajectories)} optimal trajectories")

    n_models = 13 if optimal_trajectories else 9
    step = 0

    summary: list[tuple[str, int, str]] = []
    from productsim.training.bc_trainer import BCTrainer

    t_start_all = time.time()

    # --- 1. BC (all sources, including optimal if available) ---
    step += 1
    all_for_bc = trajectories + optimal_trajectories
    console.print(f"\n[bold]{step}/{n_models} Training BC (all sources)...[/bold]")
    bc_dataset = build_bc_dataset(all_for_bc)
    console.print(f"  Dataset: {len(bc_dataset)} examples")

    t0 = time.time()
    bc_trainer = BCTrainer(hidden=hidden, lr=lr, seed=seed)
    bc_history = bc_trainer.train(bc_dataset, epochs=epochs, batch_size=batch_size)
    bc_path = MODELS_DIR / "bc.pt"
    bc_trainer.save(bc_path)
    (MODELS_DIR / "bc_history.json").write_text(json.dumps(bc_history))
    summary.append(("bc", len(bc_dataset), f"loss={bc_history[-1]:.4f} ({_elapsed(t0)})"))
    console.print(f"  Done in {_elapsed(t0)}")

    # --- 2. BC (greedy only) ---
    step += 1
    console.print(f"\n[bold]{step}/{n_models} Training BC (greedy-only)...[/bold]")
    bc_greedy_dataset = build_bc_dataset(trajectories, source_policies={"informed_greedy"})
    console.print(f"  Dataset: {len(bc_greedy_dataset)} examples")
    bc_greedy_trainer = BCTrainer(hidden=hidden, lr=lr, seed=seed)
    bc_greedy_history = bc_greedy_trainer.train(bc_greedy_dataset, epochs=epochs, batch_size=batch_size)
    bc_greedy_path = MODELS_DIR / "bc_greedy.pt"
    bc_greedy_trainer.save(bc_greedy_path)
    (MODELS_DIR / "bc_greedy_history.json").write_text(json.dumps(bc_greedy_history))
    summary.append(("bc_greedy", len(bc_greedy_dataset), f"loss={bc_greedy_history[-1]:.4f}"))

    # --- 3. BC (optimal only, if available) ---
    if optimal_trajectories:
        step += 1
        console.print(f"\n[bold]{step}/{n_models} Training BC (optimal-only)...[/bold]")
        bc_opt_dataset = build_bc_dataset(optimal_trajectories, source_policies={"optimal"})
        console.print(f"  Dataset: {len(bc_opt_dataset)} examples")
        if bc_opt_dataset:
            bc_opt_trainer = BCTrainer(hidden=hidden, lr=lr, seed=seed)
            bc_opt_history = bc_opt_trainer.train(bc_opt_dataset, epochs=epochs, batch_size=batch_size)
            bc_opt_path = MODELS_DIR / "bc_optimal.pt"
            bc_opt_trainer.save(bc_opt_path)
            (MODELS_DIR / "bc_optimal_history.json").write_text(json.dumps(bc_opt_history))
            summary.append(("bc_optimal", len(bc_opt_dataset), f"loss={bc_opt_history[-1]:.4f}"))
        else:
            console.print("  [yellow]Skipped (no optimal BC examples)[/yellow]")

        # --- 3b. BC (greedy + optimal mix) ---
        step += 1
        console.print(f"\n[bold]{step}/{n_models} Training BC (greedy+optimal mix)...[/bold]")
        bc_mix_dataset = build_bc_dataset(
            trajectories + optimal_trajectories,
            source_policies={"informed_greedy", "optimal"},
        )
        console.print(f"  Dataset: {len(bc_mix_dataset)} examples")
        if bc_mix_dataset:
            bc_mix_trainer = BCTrainer(hidden=hidden, lr=lr, seed=seed)
            bc_mix_history = bc_mix_trainer.train(bc_mix_dataset, epochs=epochs, batch_size=batch_size)
            bc_mix_path = MODELS_DIR / "bc_mix.pt"
            bc_mix_trainer.save(bc_mix_path)
            (MODELS_DIR / "bc_mix_history.json").write_text(json.dumps(bc_mix_history))
            summary.append(("bc_mix", len(bc_mix_dataset), f"loss={bc_mix_history[-1]:.4f}"))
        else:
            console.print("  [yellow]Skipped (no greedy+optimal BC examples)[/yellow]")

    # --- BC (all policies — mixed quality, closest to real-world data) ---
    step += 1
    console.print(f"\n[bold]{step}/{n_models} Training BC (all policies)...[/bold]")
    bc_all_dataset = build_bc_dataset(
        all_for_bc,
        source_policies={t.policy_name for t in all_for_bc},
    )
    console.print(f"  Dataset: {len(bc_all_dataset)} examples")
    if bc_all_dataset:
        bc_all_trainer = BCTrainer(hidden=hidden, lr=lr, seed=seed)
        bc_all_history = bc_all_trainer.train(bc_all_dataset, epochs=epochs, batch_size=batch_size)
        bc_all_path = MODELS_DIR / "bc_all.pt"
        bc_all_trainer.save(bc_all_path)
        (MODELS_DIR / "bc_all_history.json").write_text(json.dumps(bc_all_history))
        summary.append(("bc_all", len(bc_all_dataset), f"loss={bc_all_history[-1]:.4f}"))
    else:
        console.print("  [yellow]Skipped (no BC examples)[/yellow]")

    # --- 4. Preference ---
    step += 1
    console.print(f"\n[bold]{step}/{n_models} Training Preference model...[/bold]")
    pref_dataset = build_preference_pairs(trajectories, seed=seed)
    console.print(f"  Dataset: {len(pref_dataset)} pairs")
    if pref_dataset:
        from productsim.training.preference_trainer import PreferenceTrainer

        pref_trainer = PreferenceTrainer(hidden=hidden, lr=lr, seed=seed)
        pref_history = pref_trainer.train(pref_dataset, epochs=epochs, batch_size=batch_size)
        pref_path = MODELS_DIR / "pref.pt"
        pref_trainer.save(pref_path)
        (MODELS_DIR / "pref_history.json").write_text(json.dumps(pref_history))
        summary.append(("pref", len(pref_dataset), f"loss={pref_history[-1]:.4f}"))
    else:
        console.print("  [yellow]Skipped (no preference pairs)[/yellow]")

    # --- CQL ---
    step += 1
    console.print(f"\n[bold]{step}/{n_models} Training CQL...[/bold]")
    rl_dataset = build_offline_rl_dataset(trajectories)
    console.print(f"  Dataset: {len(rl_dataset)} transitions")
    from productsim.training.offline_rl_trainer import CQLTrainer

    cql_trainer = CQLTrainer(hidden=hidden, lr=lr, seed=seed)
    cql_history = cql_trainer.train(rl_dataset, epochs=epochs, batch_size=batch_size)
    cql_path = MODELS_DIR / "cql.pt"
    cql_trainer.save(cql_path)
    (MODELS_DIR / "cql_history.json").write_text(json.dumps(cql_history))
    summary.append(("cql", len(rl_dataset), f"loss={cql_history[-1]:.4f}"))

    # --- IQL ---
    step += 1
    console.print(f"\n[bold]{step}/{n_models} Training IQL...[/bold]")
    from productsim.training.iql_trainer import IQLTrainer

    iql_trainer = IQLTrainer(hidden=hidden, lr=lr, seed=seed)
    iql_history = iql_trainer.train(rl_dataset, epochs=epochs, batch_size=batch_size)
    iql_path = MODELS_DIR / "iql.pt"
    iql_trainer.save(iql_path)
    (MODELS_DIR / "iql_history.json").write_text(json.dumps(iql_history))
    summary.append(("iql", len(rl_dataset), f"loss={iql_history[-1]:.4f}"))

    # --- AWAC ---
    step += 1
    console.print(f"\n[bold]{step}/{n_models} Training AWAC...[/bold]")
    from productsim.training.awac_trainer import AWACTrainer

    awac_trainer = AWACTrainer(hidden=hidden, lr=3e-4, seed=seed)
    awac_history = awac_trainer.train(rl_dataset, epochs=epochs, batch_size=batch_size)
    awac_path = MODELS_DIR / "awac.pt"
    awac_trainer.save(awac_path)
    (MODELS_DIR / "awac_history.json").write_text(json.dumps(awac_history))
    summary.append(("awac", len(rl_dataset), f"loss={awac_history[-1]:.4f}"))

    # --- IRL reward model ---
    step += 1
    console.print(f"\n[bold]{step}/{n_models} Training IRL reward model...[/bold]")
    all_for_irl = trajectories + optimal_trajectories
    from productsim.training.irl_trainer import IRLTrainer, compare_rewards as irl_compare

    expert_trajs, bg_trajs = IRLTrainer.split_expert_background(all_for_irl, mode="optimal")
    if expert_trajs and bg_trajs:
        t0 = time.time()
        irl_trainer = IRLTrainer(hidden=hidden, lr=lr, seed=seed)
        irl_history = irl_trainer.train(expert_trajs, bg_trajs, epochs=epochs, batch_size=batch_size)
        irl_path = MODELS_DIR / "irl_reward.pt"
        irl_trainer.save(irl_path)
        (MODELS_DIR / "irl_history.json").write_text(json.dumps(irl_history))

        irl_metrics = irl_compare(all_for_irl, irl_trainer.reward_model)
        (MODELS_DIR / "irl_reward_comparison.json").write_text(json.dumps(irl_metrics, indent=2))
        summary.append(("irl_reward", len(expert_trajs), f"corr={irl_metrics['correlation']:.3f} ({_elapsed(t0)})"))

        # --- IRL policy (AWAC with IRL-relabeled rewards) ---
        step += 1
        console.print(f"\n[bold]{step}/{n_models} Training IRL policy (AWAC on IRL rewards)...[/bold]")
        from productsim.data.dataset_builder import build_irl_dataset
        t0 = time.time()
        irl_dataset = build_irl_dataset(all_for_irl, irl_trainer.reward_model)
        console.print(f"  IRL-relabeled dataset: {len(irl_dataset)} transitions")
        irl_pol_trainer = AWACTrainer(hidden=hidden, lr=3e-4, seed=seed)
        irl_pol_history = irl_pol_trainer.train(irl_dataset, epochs=epochs, batch_size=batch_size)
        irl_pol_path = MODELS_DIR / "irl_awac.pt"
        irl_pol_trainer.save(irl_pol_path)
        (MODELS_DIR / "irl_awac_history.json").write_text(json.dumps(irl_pol_history))
        summary.append(("irl_awac", len(irl_dataset), f"loss={irl_pol_history[-1]:.4f} ({_elapsed(t0)})"))

        # --- IRL CQL (CQL with IRL-relabeled rewards) ---
        step += 1
        console.print(f"\n[bold]{step}/{n_models} Training IRL CQL (CQL on IRL rewards)...[/bold]")
        t0 = time.time()
        irl_cql_trainer = CQLTrainer(hidden=hidden, lr=lr, seed=seed)
        irl_cql_history = irl_cql_trainer.train(irl_dataset, epochs=epochs, batch_size=batch_size)
        irl_cql_path = MODELS_DIR / "irl_cql.pt"
        irl_cql_trainer.save(irl_cql_path)
        (MODELS_DIR / "irl_cql_history.json").write_text(json.dumps(irl_cql_history))
        summary.append(("irl_cql", len(irl_dataset), f"loss={irl_cql_history[-1]:.4f} ({_elapsed(t0)})"))

        # --- IRL IQL (IQL with IRL-relabeled rewards) ---
        step += 1
        console.print(f"\n[bold]{step}/{n_models} Training IRL IQL (IQL on IRL rewards)...[/bold]")
        t0 = time.time()
        irl_iql_trainer = IQLTrainer(hidden=hidden, lr=lr, seed=seed)
        irl_iql_history = irl_iql_trainer.train(irl_dataset, epochs=epochs, batch_size=batch_size)
        irl_iql_path = MODELS_DIR / "irl_iql.pt"
        irl_iql_trainer.save(irl_iql_path)
        (MODELS_DIR / "irl_iql_history.json").write_text(json.dumps(irl_iql_history))
        summary.append(("irl_iql", len(irl_dataset), f"loss={irl_iql_history[-1]:.4f} ({_elapsed(t0)})"))
    else:
        console.print("  [yellow]Skipped IRL (need optimal trajectories as expert demos)[/yellow]")
        console.print("  Run: uv run sim generate-trajectories --policy optimal --n 50")

    # --- Summary ---
    table = Table(title="Training Summary (Offline)")
    table.add_column("Model", style="cyan")
    table.add_column("Dataset Size", style="green")
    table.add_column("Final Loss", style="yellow")
    for name, size, loss in summary:
        table.add_row(name, str(size), loss)
    console.print(table)
    console.print(f"[green]All offline models trained successfully in {_elapsed(t_start_all)}.[/green]")


# ---------------------------------------------------------------------------
# train-all-online
# ---------------------------------------------------------------------------
@app.command()
def train_all_online(
    episodes: int = typer.Option(500, help="Training episodes per method"),
    hidden: int = typer.Option(128, help="Hidden layer size"),
    seed: int = typer.Option(0, help="Random seed"),
    products_dir: Path = typer.Option(PRODUCTS_DIR, "--products", help="Products directory"),
) -> None:
    """Train all online RL models: DQN, PPO (+ IRL variants if irl_reward.pt exists).

    Trains up to 4 models: DQN, IRL DQN, PPO, IRL PPO.
    IRL variants are auto-trained when data/models/irl_reward.pt exists.
    """
    setup_logging()
    ensure_dirs()

    from productsim.schemas.product import ProductBrief, ProductHidden

    hidden_path = products_dir / "hidden.jsonl"
    brief_path = products_dir / "briefs.jsonl"

    if not hidden_path.exists() or not brief_path.exists():
        console.print("[red]Products not found. Run generate-products first.[/red]")
        raise typer.Exit(1)

    hiddens = [ProductHidden.model_validate_json(line) for line in hidden_path.read_text().strip().split("\n")]
    briefs = [ProductBrief.model_validate_json(line) for line in brief_path.read_text().strip().split("\n")]
    products = list(zip(hiddens, briefs))

    split_idx = int(len(products) * 0.8)
    train_products = products[:split_idx]

    # Check for IRL reward model
    irl_model = None
    irl_path = MODELS_DIR / "irl_reward.pt"
    if irl_path.exists():
        import torch
        from productsim.training.irl_reward import IRLRewardModel
        irl_model = IRLRewardModel(hidden=hidden)
        irl_model.load_state_dict(torch.load(irl_path, weights_only=True))
        irl_model.eval()
        console.print(f"  IRL reward model loaded from {irl_path}")

    n_models = 4 if irl_model else 2
    step = 0
    t_start_all = time.time()

    # --- DQN ---
    step += 1
    console.print(f"\n[bold]{step}/{n_models} DQN (hand-coded reward)[/bold]")
    _train_dqn_single(
        train_products, episodes, lr=1e-4, hidden=hidden, gamma=0.99,
        buffer_size=50_000, batch_size=64, epsilon_start=1.0, epsilon_end=0.05,
        train_steps=4, seed=seed, irl_reward_model=None,
        out=MODELS_DIR / "dqn.pt", label="DQN",
    )

    # --- IRL DQN ---
    if irl_model:
        step += 1
        console.print(f"\n[bold]{step}/{n_models} IRL DQN (IRL reward)[/bold]")
        _train_dqn_single(
            train_products, episodes, lr=1e-4, hidden=hidden, gamma=0.99,
            buffer_size=50_000, batch_size=64, epsilon_start=1.0, epsilon_end=0.05,
            train_steps=4, seed=seed, irl_reward_model=irl_model,
            out=MODELS_DIR / "irl_dqn.pt", label="IRL DQN",
        )

    # --- PPO ---
    step += 1
    console.print(f"\n[bold]{step}/{n_models} PPO (hand-coded reward)[/bold]")
    _train_ppo_single(
        train_products, episodes, hidden=hidden, lr_actor=3e-4, lr_critic=1e-3,
        gamma=0.99, clip_eps=0.2, ppo_epochs=4, rollouts_per_update=4,
        seed=seed, irl_reward_model=None,
        out=MODELS_DIR / "ppo.pt", label="PPO",
    )

    # --- IRL PPO ---
    if irl_model:
        step += 1
        console.print(f"\n[bold]{step}/{n_models} IRL PPO (IRL reward)[/bold]")
        _train_ppo_single(
            train_products, episodes, hidden=hidden, lr_actor=3e-4, lr_critic=1e-3,
            gamma=0.99, clip_eps=0.2, ppo_epochs=4, rollouts_per_update=4,
            seed=seed, irl_reward_model=irl_model,
            out=MODELS_DIR / "irl_ppo.pt", label="IRL PPO",
        )

    console.print(f"\n[green]All online models trained in {_elapsed(t_start_all)}.[/green]")


# ---------------------------------------------------------------------------
# eval-policy
# ---------------------------------------------------------------------------
@app.command()
def eval_policy(
    model: Path = typer.Option(..., help="Path to trained model"),
    model_type: str = typer.Option(..., "--model-type", help="Model type: bc, pref, cql, or iql"),
    seed: int = typer.Option(0, help="Random seed"),
    hidden: int = typer.Option(128, help="Hidden layer size (must match training)"),
    compare: str = typer.Option("random,heuristic,informed_greedy", help="Comma-separated baseline policies to compare"),
    products_dir: Path = typer.Option(PRODUCTS_DIR, "--products", help="Products directory"),
    trajectories_dir: Path = typer.Option(TRAJECTORIES_DIR, "--trajectories", help="Trajectories dir (for test split)"),
    out: Path = typer.Option(METRICS_DIR / "eval_results.json", help="Output results path"),
) -> None:
    """Evaluate a trained policy on held-out test products."""
    setup_logging()
    ensure_dirs()

    from productsim.schemas.product import ProductBrief, ProductHidden
    from productsim.eval.evaluator import evaluate_policy
    from productsim.training.learned_policy import LearnedPolicy
    from productsim.policies.random_policy import RandomPolicy
    from productsim.policies.heuristic_policy import HeuristicPolicy
    from productsim.policies.informed_greedy_policy import InformedGreedyPolicy

    # Load test products
    test_ids_path = trajectories_dir / "test_product_ids.json"
    hidden_path = products_dir / "hidden.jsonl"
    brief_path = products_dir / "briefs.jsonl"

    hiddens = [ProductHidden.model_validate_json(line) for line in hidden_path.read_text().strip().split("\n")]
    briefs = [ProductBrief.model_validate_json(line) for line in brief_path.read_text().strip().split("\n")]
    all_products = list(zip(hiddens, briefs))

    if test_ids_path.exists():
        test_ids = set(json.loads(test_ids_path.read_text()))
        test_products = [(h, b) for h, b in all_products if b.product_id in test_ids]
    else:
        # Default: last 20%
        split_idx = int(len(all_products) * 0.8)
        test_products = all_products[split_idx:]

    console.print(f"Evaluating on {len(test_products)} test products")

    # Evaluate learned policy
    learned = LearnedPolicy(str(model), model_type, hidden=hidden)  # type: ignore[arg-type]
    learned_metrics, learned_trajs = evaluate_policy(learned, test_products, seed=seed)

    results: dict[str, dict] = {
        f"learned_{model_type}": learned_metrics.model_dump(),
    }

    # Collect all eval trajectories for dashboard
    all_eval_trajs = list(learned_trajs)

    # Evaluate baselines
    baseline_map = {
        "random": RandomPolicy(),
        "heuristic": HeuristicPolicy(),
        "informed_greedy": InformedGreedyPolicy(),
    }

    for name in compare.split(","):
        name = name.strip()
        if name in baseline_map:
            metrics, baseline_trajs = evaluate_policy(baseline_map[name], test_products, seed=seed)
            results[name] = metrics.model_dump()
            all_eval_trajs.extend(baseline_trajs)

    # Print results table
    table = Table(title="Policy Evaluation Results")
    table.add_column("Policy", style="cyan")
    table.add_column("Reward", style="green")
    table.add_column("Conv Impr%", style="green")
    table.add_column("Churn Red%", style="green")
    table.add_column("Final Rev", style="green")
    table.add_column("Gate Acc", style="yellow")
    table.add_column("Coherence", style="yellow")
    table.add_column("Diversity")

    for name, m in results.items():
        table.add_row(
            name,
            f"{m['mean_reward']:.3f}",
            f"{m['pct_conversion_improvement']:.3f}",
            f"{m['pct_churn_reduction']:.3f}",
            f"{m.get('mean_final_revenue', 0.0):,.0f}",
            f"{m['gate_accuracy']:.3f}",
            f"{m['strategy_coherence']:.3f}",
            f"{m['action_diversity']:.3f}",
        )
    console.print(table)

    # Save results
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    console.print(f"Results saved to {out}")

    # Save eval trajectories for dashboard
    eval_traj_path = trajectories_dir / "eval_trajectories.jsonl"
    with open(eval_traj_path, "w") as f:
        for traj in all_eval_trajs:
            f.write(traj.model_dump_json() + "\n")
    console.print(f"Eval trajectories saved to {eval_traj_path} ({len(all_eval_trajs)} trajectories)")

    # Try to generate plot
    try:
        from productsim.eval.plotting import plot_eval_comparison
        from productsim.schemas.training import EvalMetrics

        metrics_dict = {
            name: EvalMetrics.model_validate(m) for name, m in results.items()
        }

        # Load training histories if available
        histories: dict[str, list[float]] = {}
        for hist_name in ["bc_history.json", "bc_greedy_history.json", "pref_history.json", "cql_history.json", "iql_history.json"]:
            hist_path = MODELS_DIR / hist_name
            if hist_path.exists():
                histories[hist_name.replace("_history.json", "")] = json.loads(hist_path.read_text())

        plot_path = METRICS_DIR / "eval_plot.png"
        plot_eval_comparison(metrics_dict, plot_path, histories or None)
    except Exception as e:
        console.print(f"[yellow]Could not generate plot: {e}[/yellow]")


# ---------------------------------------------------------------------------
# eval-all
# ---------------------------------------------------------------------------
@app.command()
def eval_all(
    seed: int = typer.Option(0, help="Random seed"),
    hidden: int = typer.Option(128, help="Hidden layer size (must match training)"),
    llm_n: int = typer.Option(0, "--llm-n", help="Number of products for LLM eval (0=skip)"),
    optimal_n: int = typer.Option(0, "--optimal-n", help="Number of products for optimal policy eval (0=skip)"),
    beam_width: int = typer.Option(200, "--beam-width", help="Beam width for optimal policy"),
    sft_model: Optional[str] = typer.Option(None, "--sft-model", help="SFT base model path (e.g. mlx-community/Llama-3.2-1B-Instruct-4bit)"),
    sft_adapter: Optional[str] = typer.Option(None, "--sft-adapter", help="SFT adapter path"),
    sft_all_adapter: Optional[str] = typer.Option(None, "--sft-all-adapter", help="SFT adapter path for sft_all variant (trained on all policies)"),
    products_dir: Path = typer.Option(PRODUCTS_DIR, "--products", help="Products directory"),
    trajectories_dir: Path = typer.Option(TRAJECTORIES_DIR, "--trajectories", help="Trajectories dir (for test split)"),
    out: Path = typer.Option(METRICS_DIR / "eval_results.json", help="Output results path"),
) -> None:
    """Evaluate ALL trained models + baselines in one pass.

    Auto-detects .pt files in data/models/ and evaluates each alongside
    random, heuristic, and informed_greedy baselines.
    Use --llm-n and --optimal-n to include LLM and optimal beam search policies.
    """
    setup_logging()
    ensure_dirs()

    from productsim.schemas.product import ProductBrief, ProductHidden
    from productsim.eval.evaluator import evaluate_policy
    from productsim.training.learned_policy import LearnedPolicy
    from productsim.policies.random_policy import RandomPolicy
    from productsim.policies.heuristic_policy import HeuristicPolicy
    from productsim.policies.informed_greedy_policy import InformedGreedyPolicy

    # Load test products
    test_ids_path = trajectories_dir / "test_product_ids.json"
    hidden_path = products_dir / "hidden.jsonl"
    brief_path = products_dir / "briefs.jsonl"

    if not hidden_path.exists() or not brief_path.exists():
        console.print("[red]Products not found. Run generate-products first.[/red]")
        raise typer.Exit(1)

    hiddens = [ProductHidden.model_validate_json(line) for line in hidden_path.read_text().strip().split("\n")]
    briefs = [ProductBrief.model_validate_json(line) for line in brief_path.read_text().strip().split("\n")]
    all_products = list(zip(hiddens, briefs))

    if test_ids_path.exists():
        test_ids = set(json.loads(test_ids_path.read_text()))
        test_products = [(h, b) for h, b in all_products if b.product_id in test_ids]
    else:
        split_idx = int(len(all_products) * 0.8)
        test_products = all_products[split_idx:]

    console.print(f"Evaluating on {len(test_products)} test products")

    results: dict[str, dict] = {}
    all_eval_trajs = []

    # --- Baselines ---
    baseline_policies = {
        "random": RandomPolicy(),
        "heuristic": HeuristicPolicy(),
        "informed_greedy": InformedGreedyPolicy(),
    }

    for name, pol in baseline_policies.items():
        console.print(f"  Evaluating baseline: {name}...")
        metrics, trajs = evaluate_policy(pol, test_products, seed=seed)
        results[name] = metrics.model_dump()
        all_eval_trajs.extend(trajs)

    # --- Auto-detect trained models ---
    model_type_map = {
        "bc.pt": "bc",
        "bc_greedy.pt": "bc",
        "bc_optimal.pt": "bc",
        "bc_mix.pt": "bc",
        "bc_all.pt": "bc",
        "pref.pt": "pref",
        "cql.pt": "cql",
        "iql.pt": "iql",
        "dqn.pt": "dqn",
        "awac.pt": "bc",
        "ppo.pt": "bc",
        "irl_awac.pt": "bc",
        "irl_cql.pt": "cql",
        "irl_iql.pt": "iql",
        "irl_dqn.pt": "dqn",
        "irl_ppo.pt": "bc",
        # dt.pt handled separately (uses DTPolicy, not LearnedPolicy)
    }

    found_models: list[tuple[str, Path, str]] = []
    for filename, model_type in model_type_map.items():
        model_path = MODELS_DIR / filename
        if model_path.exists():
            label = filename.replace(".pt", "")
            found_models.append((label, model_path, model_type))

    if not found_models:
        console.print("[yellow]No trained models found in data/models/. Train models first.[/yellow]")
    else:
        console.print(f"  Found trained models: {[f[0] for f in found_models]}")

    for label, model_path, model_type in found_models:
        console.print(f"  Evaluating learned model: {label} ({model_type})...")
        try:
            learned = LearnedPolicy(str(model_path), model_type, hidden=hidden, label=label)  # type: ignore[arg-type]
            metrics, trajs = evaluate_policy(learned, test_products, seed=seed)
            results[label] = metrics.model_dump()
            all_eval_trajs.extend(trajs)
        except Exception as e:
            console.print(f"[red]  Failed to evaluate {label}: {e}[/red]")

    # --- Decision Transformer ---
    dt_path = MODELS_DIR / "dt.pt"
    if dt_path.exists():
        console.print("  Evaluating Decision Transformer...")
        try:
            from productsim.training.dt_policy import DTPolicy
            dt_pol = DTPolicy(str(dt_path), hidden=hidden, label="dt")
            metrics, trajs = evaluate_policy(dt_pol, test_products, seed=seed)
            results["dt"] = metrics.model_dump()
            all_eval_trajs.extend(trajs)
        except Exception as e:
            console.print(f"[red]  Failed to evaluate DT: {e}[/red]")

    # --- SFT policy ---
    if sft_model:
        console.print(f"  Evaluating SFT policy ({sft_model})...")
        try:
            from productsim.policies.sft_policy import SFTPolicy
            sft_pol = SFTPolicy(model_path=sft_model, adapter_path=sft_adapter)
            metrics, trajs = evaluate_policy(sft_pol, test_products, seed=seed)
            results["sft"] = metrics.model_dump()
            all_eval_trajs.extend(trajs)
        except ImportError as e:
            console.print(f"[yellow]  SFT dependencies not installed: {e}[/yellow]")
        except Exception as e:
            console.print(f"[red]  SFT eval failed: {e}[/red]")

    # --- SFT (all policies) variant ---
    if sft_all_adapter:
        _sft_all_model = sft_model or "mlx-community/Llama-3.2-1B-Instruct-4bit"
        console.print(f"  Evaluating SFT_ALL policy ({_sft_all_model}, adapter={sft_all_adapter})...")
        try:
            from productsim.policies.sft_policy import SFTPolicy
            sft_all_pol = SFTPolicy(model_path=_sft_all_model, adapter_path=sft_all_adapter)
            metrics, trajs = evaluate_policy(sft_all_pol, test_products, seed=seed)
            results["sft_all"] = metrics.model_dump()
            all_eval_trajs.extend(trajs)
        except ImportError as e:
            console.print(f"[yellow]  SFT dependencies not installed: {e}[/yellow]")
        except Exception as e:
            console.print(f"[red]  SFT_ALL eval failed: {e}[/red]")

    # --- Optimal beam search policy ---
    if optimal_n > 0:
        from productsim.policies.optimal_policy import OptimalPolicy

        optimal_products = test_products[:optimal_n]
        console.print(f"  Evaluating optimal policy on {len(optimal_products)} products (beam_width={beam_width})...")
        optimal_pol = OptimalPolicy(beam_width=beam_width)
        for h, b in optimal_products:
            optimal_pol.precompute(h, b, seed=seed)
        metrics, trajs = evaluate_policy(optimal_pol, optimal_products, seed=seed)
        results["optimal"] = metrics.model_dump()
        all_eval_trajs.extend(trajs)

    # --- LLM policy ---
    if llm_n > 0:
        try:
            from productsim.policies.llm_policy import LLMPolicy

            llm_products = test_products[:llm_n]
            console.print(f"  Evaluating LLM policy on {len(llm_products)} products...")
            llm_pol = LLMPolicy()
            metrics, trajs = evaluate_policy(llm_pol, llm_products, seed=seed)
            results["llm"] = metrics.model_dump()
            all_eval_trajs.extend(trajs)
        except ImportError:
            console.print("[yellow]  OpenAI not installed, skipping LLM eval[/yellow]")
        except Exception as e:
            console.print(f"[red]  LLM eval failed: {e}[/red]")

    # --- Compute IRL reward per policy (if IRL model exists) ---
    irl_reward_per_policy: dict[str, float] = {}
    irl_model_path = MODELS_DIR / "irl_reward.pt"
    if irl_model_path.exists() and all_eval_trajs:
        try:
            import torch
            import torch.nn.functional as F
            from productsim.training.irl_reward import IRLRewardModel
            from productsim.training.features import featurize_state
            from productsim.sim.action_registry import NUM_ACTIONS, template_to_index

            irl_model = IRLRewardModel(hidden=hidden)
            irl_model.load_state_dict(torch.load(irl_model_path, weights_only=True))
            irl_model.eval()

            # Group trajectories by policy and compute mean IRL reward
            by_policy_trajs: dict[str, list] = {}
            for traj in all_eval_trajs:
                by_policy_trajs.setdefault(traj.policy_name, []).append(traj)

            for pol_name, trajs in by_policy_trajs.items():
                irl_total = 0.0
                n_steps = 0
                for traj in trajs:
                    for trans in traj.transitions:
                        state_feats = featurize_state(trans.state)
                        action_idx = template_to_index(trans.action.current_step.template_id)
                        s_t = torch.tensor(state_feats, dtype=torch.float32).unsqueeze(0)
                        a_t = F.one_hot(torch.tensor([action_idx], dtype=torch.long), NUM_ACTIONS).float()
                        with torch.no_grad():
                            irl_total += irl_model(s_t, a_t).item()
                        n_steps += 1
                irl_reward_per_policy[pol_name] = irl_total / max(n_steps, 1)

            console.print(f"  Computed IRL reward for {len(irl_reward_per_policy)} policies")
        except Exception as e:
            console.print(f"[yellow]  Could not compute IRL rewards: {e}[/yellow]")

    has_irl = bool(irl_reward_per_policy)

    # --- Print results table ---
    table = Table(title="Policy Evaluation Results (all models)")
    table.add_column("Policy", style="cyan")
    table.add_column("Reward", style="green")
    if has_irl:
        table.add_column("IRL Reward", style="green")
    table.add_column("Conv Impr%", style="green")
    table.add_column("Churn Red%", style="green")
    table.add_column("Final Rev", style="green")
    table.add_column("Pop. Benefit", style="magenta")
    table.add_column("Profit", style="magenta")
    table.add_column("Gate Acc", style="yellow")
    table.add_column("Coherence", style="yellow")
    table.add_column("Diversity")
    table.add_column("Ind. Pivot", style="blue")

    for name, m in results.items():
        row = [
            name,
            f"{m['mean_reward']:.3f}",
        ]
        if has_irl:
            row.append(f"{irl_reward_per_policy.get(name, 0.0):.4f}")
        row.extend([
            f"{m['pct_conversion_improvement']:.3f}",
            f"{m['pct_churn_reduction']:.3f}",
            f"{m.get('mean_final_revenue', 0.0):,.0f}",
            f"{m.get('mean_pop_benefit', 0):.0f}",
            f"{m.get('mean_profit', 0):.2f}",
            f"{m['gate_accuracy']:.3f}",
            f"{m['strategy_coherence']:.3f}",
            f"{m['action_diversity']:.3f}",
            f"{m.get('indication_pivot_rate', 0):.3f}",
        ])
        table.add_row(*row)
    console.print(table)

    # Inject IRL reward into results dict for JSON output
    if has_irl:
        for name in results:
            results[name]["mean_irl_reward"] = irl_reward_per_policy.get(name, 0.0)

    # Save results
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    console.print(f"Results saved to {out}")

    # Save eval trajectories for dashboard
    eval_traj_path = trajectories_dir / "eval_trajectories.jsonl"
    with open(eval_traj_path, "w") as f:
        for traj in all_eval_trajs:
            f.write(traj.model_dump_json() + "\n")
    console.print(f"Eval trajectories saved to {eval_traj_path} ({len(all_eval_trajs)} trajectories)")

    # Try to generate plot
    try:
        from productsim.eval.plotting import plot_eval_comparison
        from productsim.schemas.training import EvalMetrics

        metrics_dict = {
            name: EvalMetrics.model_validate(m) for name, m in results.items()
        }

        histories: dict[str, list[float]] = {}
        for hist_name in ["bc_history.json", "bc_greedy_history.json", "bc_all_history.json", "pref_history.json", "cql_history.json", "iql_history.json", "dqn_history.json", "awac_history.json", "ppo_history.json", "dt_history.json", "irl_history.json", "irl_awac_history.json", "irl_cql_history.json", "irl_iql_history.json", "irl_dqn_history.json", "irl_ppo_history.json"]:
            hist_path = MODELS_DIR / hist_name
            if hist_path.exists():
                histories[hist_name.replace("_history.json", "")] = json.loads(hist_path.read_text())

        plot_path = METRICS_DIR / "eval_plot.png"
        plot_eval_comparison(metrics_dict, plot_path, histories or None)
        console.print(f"Comparison plot saved to {plot_path}")
    except Exception as e:
        console.print(f"[yellow]Could not generate plot: {e}[/yellow]")


# ---------------------------------------------------------------------------
# train-irl
# ---------------------------------------------------------------------------
@app.command()
def train_irl(
    epochs: int = typer.Option(100, help="Training epochs"),
    lr: float = typer.Option(1e-3, help="Learning rate"),
    reg: float = typer.Option(0.01, "--reg", help="L2 regularization coefficient"),
    hidden: int = typer.Option(128, help="Hidden layer size"),
    batch_size: int = typer.Option(64, help="Batch size"),
    mode: str = typer.Option("optimal", "--mode", help="Expert selection: 'optimal' (by policy name) or 'mixed' (by reward percentile)"),
    expert_percentile: float = typer.Option(75.0, "--expert-percentile", help="For mixed mode: top N%% by reward become expert"),
    seed: int = typer.Option(0, help="Random seed"),
    trajectories_dir: Path = typer.Option(TRAJECTORIES_DIR, "--trajectories", help="Trajectories directory"),
    out: Path = typer.Option(MODELS_DIR / "irl_reward.pt", help="Output IRL reward model path"),
) -> None:
    """Train IRL reward model from expert demonstrations (MaxEnt IRL)."""
    setup_logging()
    ensure_dirs()

    from productsim.schemas.state import Trajectory
    from productsim.training.irl_trainer import IRLTrainer, compare_rewards

    # Load all trajectories
    all_trajs: list[Trajectory] = []
    traj_path = trajectories_dir / "trajectories.jsonl"
    if traj_path.exists():
        all_trajs.extend(
            Trajectory.model_validate_json(line)
            for line in traj_path.read_text().strip().split("\n")
            if line.strip()
        )
    optimal_path = trajectories_dir / "optimal_trajectories.jsonl"
    if optimal_path.exists():
        all_trajs.extend(
            Trajectory.model_validate_json(line)
            for line in optimal_path.read_text().strip().split("\n")
            if line.strip()
        )

    if not all_trajs:
        console.print("[red]No trajectories found. Run generate-trajectories first.[/red]")
        raise typer.Exit(1)

    # Split expert / background
    expert, background = IRLTrainer.split_expert_background(
        all_trajs, mode=mode, expert_percentile=expert_percentile,
    )
    console.print(f"IRL split (mode={mode}): {len(expert)} expert, {len(background)} background")

    if not expert or not background:
        console.print("[red]Need both expert and background trajectories for IRL.[/red]")
        raise typer.Exit(1)

    trainer = IRLTrainer(hidden=hidden, lr=lr, reg_coeff=reg, seed=seed)
    t0 = time.time()
    history = trainer.train(expert, background, epochs=epochs, batch_size=batch_size)
    trainer.save(out)

    # Save history
    history_path = out.parent / "irl_history.json"
    history_path.write_text(json.dumps(history))

    # Compare rewards
    metrics = compare_rewards(all_trajs, trainer.reward_model)
    console.print(f"[green]IRL training complete in {_elapsed(t0)}. Model: {out}[/green]")
    console.print(f"  Correlation with hand-coded reward: {metrics['correlation']:.4f}")
    console.print(f"  Pairwise rank agreement: {metrics['rank_agreement']:.4f}")
    console.print(f"  Expert gap (IRL reward): {metrics['expert_gap']:.4f}")

    # Save comparison metrics
    metrics_path = out.parent / "irl_reward_comparison.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))


@app.command()
def train_irl_awac(
    algo: str = typer.Option("awac", "--algo", help="Downstream RL algorithm for policy training"),
    epochs: int = typer.Option(50, help="Training epochs for downstream policy"),
    lr: float = typer.Option(3e-4, help="Learning rate"),
    hidden: int = typer.Option(128, help="Hidden layer size"),
    batch_size: int = typer.Option(64, help="Batch size"),
    seed: int = typer.Option(0, help="Random seed"),
    irl_model: Path = typer.Option(MODELS_DIR / "irl_reward.pt", "--irl-model", help="Path to trained IRL reward model"),
    trajectories_dir: Path = typer.Option(TRAJECTORIES_DIR, "--trajectories", help="Trajectories directory"),
    out: Path = typer.Option(MODELS_DIR / "irl_awac.pt", help="Output policy model path"),
) -> None:
    """Train a policy using IRL-learned reward (relabels trajectories, then trains via AWAC)."""
    setup_logging()
    ensure_dirs()

    if not irl_model.exists():
        console.print(f"[red]IRL reward model not found at {irl_model}. Run train-irl first.[/red]")
        raise typer.Exit(1)

    from productsim.schemas.state import Trajectory
    from productsim.training.irl_reward import IRLRewardModel
    from productsim.data.dataset_builder import build_irl_dataset

    # Load IRL reward model
    irl_reward = IRLRewardModel(hidden=hidden)
    import torch
    irl_reward.load_state_dict(torch.load(irl_model, weights_only=True))
    irl_reward.eval()

    # Load trajectories
    all_trajs: list[Trajectory] = []
    traj_path = trajectories_dir / "trajectories.jsonl"
    if traj_path.exists():
        all_trajs.extend(
            Trajectory.model_validate_json(line)
            for line in traj_path.read_text().strip().split("\n")
            if line.strip()
        )
    optimal_path = trajectories_dir / "optimal_trajectories.jsonl"
    if optimal_path.exists():
        all_trajs.extend(
            Trajectory.model_validate_json(line)
            for line in optimal_path.read_text().strip().split("\n")
            if line.strip()
        )

    # Relabel with IRL reward
    console.print(f"Relabeling {len(all_trajs)} trajectories with IRL reward...")
    irl_dataset = build_irl_dataset(all_trajs, irl_reward)
    console.print(f"  IRL-relabeled dataset: {len(irl_dataset)} transitions")

    if not irl_dataset:
        console.print("[red]Empty IRL dataset.[/red]")
        raise typer.Exit(1)

    # Train downstream policy
    t0 = time.time()
    if algo == "awac":
        from productsim.training.awac_trainer import AWACTrainer
        trainer = AWACTrainer(hidden=hidden, lr=lr, seed=seed)
    else:
        console.print(f"[red]Unknown algo: {algo}. Currently only 'awac' is supported.[/red]")
        raise typer.Exit(1)

    history = trainer.train(irl_dataset, epochs=epochs, batch_size=batch_size)
    trainer.save(out)

    history_path = out.parent / "irl_awac_history.json"
    history_path.write_text(json.dumps(history))
    console.print(f"[green]IRL policy training complete in {_elapsed(t0)}. Model: {out}[/green]")
    if history:
        console.print(f"  Final loss: {history[-1]:.4f}")


# ---------------------------------------------------------------------------
# train-dqn
# ---------------------------------------------------------------------------
def _train_dqn_single(
    train_products: list,
    episodes: int,
    lr: float,
    hidden: int,
    gamma: float,
    buffer_size: int,
    batch_size: int,
    epsilon_start: float,
    epsilon_end: float,
    train_steps: int,
    seed: int,
    irl_reward_model: object | None,
    out: Path,
    label: str,
) -> list[dict[str, float]]:
    """Train a single DQN variant. Shared by train-dqn and train-all."""
    from productsim.training.online_rl_trainer import DQNTrainer

    console.print(f"Training {label} on {len(train_products)} products for {episodes} episodes")
    t0 = time.time()

    trainer = DQNTrainer(
        hidden=hidden, lr=lr, gamma=gamma,
        buffer_size=buffer_size, batch_size=batch_size,
        epsilon_start=epsilon_start, epsilon_end=epsilon_end,
        seed=seed,
    )
    if irl_reward_model is not None:
        trainer.irl_reward_model = irl_reward_model
        console.print("  Using IRL reward")

    history = trainer.train(
        train_products,
        episodes=episodes,
        train_steps_per_episode=train_steps,
    )
    trainer.save(out)

    hist_name = "irl_dqn_history.json" if irl_reward_model else "dqn_history.json"
    compact_history = [h["loss"] for h in history]
    (out.parent / hist_name).write_text(json.dumps(compact_history))

    if history:
        last_50 = history[-50:]
        avg_reward = sum(h["reward"] for h in last_50) / len(last_50)
        avg_loss = sum(h["loss"] for h in last_50) / len(last_50)
        console.print(f"[green]{label} training complete in {_elapsed(t0)}. Model: {out}[/green]")
        console.print(f"  Last 50 episodes: avg_reward={avg_reward:.4f}, avg_loss={avg_loss:.4f}")

    return history


@app.command()
def train_dqn(
    episodes: int = typer.Option(500, help="Number of training episodes"),
    lr: float = typer.Option(1e-4, help="Learning rate"),
    hidden: int = typer.Option(128, help="Hidden layer size"),
    gamma: float = typer.Option(0.99, help="Discount factor"),
    buffer_size: int = typer.Option(50000, "--buffer-size", help="Replay buffer capacity"),
    batch_size: int = typer.Option(64, help="Batch size"),
    epsilon_start: float = typer.Option(1.0, "--eps-start", help="Starting exploration rate"),
    epsilon_end: float = typer.Option(0.05, "--eps-end", help="Final exploration rate"),
    train_steps: int = typer.Option(4, "--train-steps", help="Gradient steps per episode"),
    irl_reward: Optional[Path] = typer.Option(None, "--irl-reward", help="Path to IRL reward model (trains only IRL variant)"),
    seed: int = typer.Option(0, help="Random seed"),
    products_dir: Path = typer.Option(PRODUCTS_DIR, "--products", help="Products directory"),
    out: Optional[Path] = typer.Option(None, help="Output model path (default: auto)"),
) -> None:
    """Train online DQN by interacting with the environment.

    Without --irl-reward: trains DQN (hand-coded reward), then also trains IRL DQN
    if data/models/irl_reward.pt exists.
    With --irl-reward: trains only the IRL variant.
    """
    setup_logging()
    ensure_dirs()

    from productsim.schemas.product import ProductBrief, ProductHidden

    # Load products (train split)
    hidden_path = products_dir / "hidden.jsonl"
    brief_path = products_dir / "briefs.jsonl"

    if not hidden_path.exists() or not brief_path.exists():
        console.print("[red]Products not found. Run generate-products first.[/red]")
        raise typer.Exit(1)

    hiddens = [ProductHidden.model_validate_json(line) for line in hidden_path.read_text().strip().split("\n")]
    briefs = [ProductBrief.model_validate_json(line) for line in brief_path.read_text().strip().split("\n")]
    products = list(zip(hiddens, briefs))

    split_idx = int(len(products) * 0.8)
    train_products = products[:split_idx]

    if irl_reward:
        # Explicit IRL-only mode
        if not irl_reward.exists():
            console.print(f"[red]IRL reward model not found at {irl_reward}. Run train-irl first.[/red]")
            raise typer.Exit(1)
        import torch
        from productsim.training.irl_reward import IRLRewardModel
        irl_model = IRLRewardModel(hidden=hidden)
        irl_model.load_state_dict(torch.load(irl_reward, weights_only=True))
        irl_model.eval()
        _train_dqn_single(
            train_products, episodes, lr, hidden, gamma, buffer_size, batch_size,
            epsilon_start, epsilon_end, train_steps, seed, irl_model,
            out or (MODELS_DIR / "irl_dqn.pt"), "IRL DQN",
        )
    else:
        # Train both: hand-coded DQN, then IRL DQN if irl_reward.pt exists
        _train_dqn_single(
            train_products, episodes, lr, hidden, gamma, buffer_size, batch_size,
            epsilon_start, epsilon_end, train_steps, seed, None,
            out or (MODELS_DIR / "dqn.pt"), "DQN",
        )
        # Auto-detect IRL reward model
        irl_path = MODELS_DIR / "irl_reward.pt"
        if irl_path.exists():
            import torch
            from productsim.training.irl_reward import IRLRewardModel
            irl_model = IRLRewardModel(hidden=hidden)
            irl_model.load_state_dict(torch.load(irl_path, weights_only=True))
            irl_model.eval()
            console.print(f"\n[bold]IRL reward model found at {irl_path} — training IRL DQN too[/bold]")
            _train_dqn_single(
                train_products, episodes, lr, hidden, gamma, buffer_size, batch_size,
                epsilon_start, epsilon_end, train_steps, seed, irl_model,
                MODELS_DIR / "irl_dqn.pt", "IRL DQN",
            )


# ---------------------------------------------------------------------------
# train-dt
# ---------------------------------------------------------------------------
@app.command()
def train_dt(
    epochs: int = typer.Option(50, help="Training epochs"),
    lr: float = typer.Option(1e-4, help="Learning rate"),
    batch_size: int = typer.Option(32, help="Batch size"),
    hidden: int = typer.Option(128, help="Hidden layer size"),
    n_layers: int = typer.Option(3, "--n-layers", help="Number of transformer layers"),
    n_heads: int = typer.Option(4, "--n-heads", help="Number of attention heads"),
    context_len: int = typer.Option(20, "--context-len", help="Context window length"),
    seed: int = typer.Option(0, help="Random seed"),
    source: str = typer.Option("informed_greedy,optimal", help="Source policies (comma-separated)"),
    trajectories_dir: Path = typer.Option(TRAJECTORIES_DIR, "--trajectories", help="Trajectories directory"),
    out: Path = typer.Option(MODELS_DIR / "dt.pt", help="Output model path"),
) -> None:
    """Train Decision Transformer on trajectory sequences."""
    setup_logging()
    ensure_dirs()

    from productsim.schemas.state import Trajectory
    from productsim.training.dt_trainer import DTTrainer

    source_policies = {s.strip() for s in source.split(",")}

    # Load trajectories from both files
    all_trajs: list[Trajectory] = []
    traj_path = trajectories_dir / "trajectories.jsonl"
    if traj_path.exists():
        all_trajs.extend(
            Trajectory.model_validate_json(line)
            for line in traj_path.read_text().strip().split("\n")
            if line.strip()
        )
    optimal_path = trajectories_dir / "optimal_trajectories.jsonl"
    if optimal_path.exists():
        all_trajs.extend(
            Trajectory.model_validate_json(line)
            for line in optimal_path.read_text().strip().split("\n")
            if line.strip()
        )

    # Filter by source policies
    filtered = [t for t in all_trajs if t.policy_name in source_policies]
    if not filtered:
        # Fall back to all trajectories
        console.print(f"[yellow]No trajectories from {source_policies}, using all {len(all_trajs)} trajectories[/yellow]")
        filtered = all_trajs

    console.print(f"Training DT on {len(filtered)} trajectories (context_len={context_len})")

    trainer = DTTrainer(
        hidden=hidden, n_layers=n_layers, n_heads=n_heads,
        context_len=context_len, lr=lr, seed=seed,
    )
    history = trainer.train(filtered, epochs=epochs, batch_size=batch_size)
    trainer.save(out)

    history_path = out.parent / "dt_history.json"
    history_path.write_text(json.dumps(history))
    console.print(f"[green]DT training complete. Model: {out}[/green]")
    if history:
        console.print(f"  Final loss: {history[-1]:.4f}")


# ---------------------------------------------------------------------------
# train-ppo
# ---------------------------------------------------------------------------
def _train_ppo_single(
    train_products: list,
    episodes: int,
    hidden: int,
    lr_actor: float,
    lr_critic: float,
    gamma: float,
    clip_eps: float,
    ppo_epochs: int,
    rollouts_per_update: int,
    seed: int,
    irl_reward_model: object | None,
    out: Path,
    label: str,
) -> list[dict[str, float]]:
    """Train a single PPO variant. Shared by train-ppo and train-all."""
    from productsim.training.ppo_trainer import PPOTrainer

    console.print(f"Training {label} on {len(train_products)} products for {episodes} episodes")
    t0 = time.time()

    trainer = PPOTrainer(
        hidden=hidden, lr_actor=lr_actor, lr_critic=lr_critic,
        gamma=gamma, clip_eps=clip_eps, ppo_epochs=ppo_epochs,
        seed=seed,
    )
    if irl_reward_model is not None:
        trainer.irl_reward_model = irl_reward_model
        console.print("  Using IRL reward")

    history = trainer.train(
        train_products,
        episodes=episodes,
        rollouts_per_update=rollouts_per_update,
    )
    trainer.save(out)

    hist_name = "irl_ppo_history.json" if irl_reward_model else "ppo_history.json"
    compact_history = [h["loss"] for h in history]
    (out.parent / hist_name).write_text(json.dumps(compact_history))

    if history:
        last_50 = history[-50:]
        avg_reward = sum(h["reward"] for h in last_50) / len(last_50)
        avg_loss = sum(h["loss"] for h in last_50) / len(last_50)
        console.print(f"[green]{label} training complete in {_elapsed(t0)}. Model: {out}[/green]")
        console.print(f"  Last 50 episodes: avg_reward={avg_reward:.4f}, avg_loss={avg_loss:.4f}")

    return history


@app.command()
def train_ppo(
    episodes: int = typer.Option(500, help="Number of training episodes"),
    lr_actor: float = typer.Option(3e-4, "--lr-actor", help="Actor learning rate"),
    lr_critic: float = typer.Option(1e-3, "--lr-critic", help="Critic learning rate"),
    hidden: int = typer.Option(128, help="Hidden layer size"),
    gamma: float = typer.Option(0.99, help="Discount factor"),
    clip_eps: float = typer.Option(0.2, "--clip-eps", help="PPO clipping epsilon"),
    ppo_epochs: int = typer.Option(4, "--ppo-epochs", help="PPO update epochs per rollout batch"),
    rollouts_per_update: int = typer.Option(4, "--rollouts-per-update", help="Episodes per PPO update"),
    irl_reward: Optional[Path] = typer.Option(None, "--irl-reward", help="Path to IRL reward model (trains only IRL variant)"),
    seed: int = typer.Option(0, help="Random seed"),
    products_dir: Path = typer.Option(PRODUCTS_DIR, "--products", help="Products directory"),
    out: Optional[Path] = typer.Option(None, help="Output model path (default: auto)"),
) -> None:
    """Train online PPO by interacting with the environment.

    Without --irl-reward: trains PPO (hand-coded reward), then also trains IRL PPO
    if data/models/irl_reward.pt exists.
    With --irl-reward: trains only the IRL variant.
    """
    setup_logging()
    ensure_dirs()

    from productsim.schemas.product import ProductBrief, ProductHidden

    hidden_path = products_dir / "hidden.jsonl"
    brief_path = products_dir / "briefs.jsonl"

    if not hidden_path.exists() or not brief_path.exists():
        console.print("[red]Products not found. Run generate-products first.[/red]")
        raise typer.Exit(1)

    hiddens = [ProductHidden.model_validate_json(line) for line in hidden_path.read_text().strip().split("\n")]
    briefs = [ProductBrief.model_validate_json(line) for line in brief_path.read_text().strip().split("\n")]
    products = list(zip(hiddens, briefs))

    split_idx = int(len(products) * 0.8)
    train_products = products[:split_idx]

    if irl_reward:
        # Explicit IRL-only mode
        if not irl_reward.exists():
            console.print(f"[red]IRL reward model not found at {irl_reward}. Run train-irl first.[/red]")
            raise typer.Exit(1)
        import torch
        from productsim.training.irl_reward import IRLRewardModel
        irl_model = IRLRewardModel(hidden=hidden)
        irl_model.load_state_dict(torch.load(irl_reward, weights_only=True))
        irl_model.eval()
        _train_ppo_single(
            train_products, episodes, hidden, lr_actor, lr_critic, gamma,
            clip_eps, ppo_epochs, rollouts_per_update, seed, irl_model,
            out or (MODELS_DIR / "irl_ppo.pt"), "IRL PPO",
        )
    else:
        # Train both: hand-coded PPO, then IRL PPO if irl_reward.pt exists
        _train_ppo_single(
            train_products, episodes, hidden, lr_actor, lr_critic, gamma,
            clip_eps, ppo_epochs, rollouts_per_update, seed, None,
            out or (MODELS_DIR / "ppo.pt"), "PPO",
        )
        irl_path = MODELS_DIR / "irl_reward.pt"
        if irl_path.exists():
            import torch
            from productsim.training.irl_reward import IRLRewardModel
            irl_model = IRLRewardModel(hidden=hidden)
            irl_model.load_state_dict(torch.load(irl_path, weights_only=True))
            irl_model.eval()
            console.print(f"\n[bold]IRL reward model found at {irl_path} — training IRL PPO too[/bold]")
            _train_ppo_single(
                train_products, episodes, hidden, lr_actor, lr_critic, gamma,
                clip_eps, ppo_epochs, rollouts_per_update, seed, irl_model,
                MODELS_DIR / "irl_ppo.pt", "IRL PPO",
            )


# ---------------------------------------------------------------------------
# prepare-sft
# ---------------------------------------------------------------------------
@app.command()
def prepare_sft(
    source: str = typer.Option("informed_greedy,optimal", help="Source policies (comma-separated). Use 'all' to include every policy."),
    val_frac: float = typer.Option(0.1, "--val-frac", help="Validation fraction"),
    seed: int = typer.Option(42, help="Random seed"),
    trajectories_dir: Path = typer.Option(TRAJECTORIES_DIR, "--trajectories", help="Trajectories directory"),
    out: Path = typer.Option(Path("data/sft"), help="Output directory"),
) -> None:
    """Prepare SFT training data from trajectories (chat-format JSONL)."""
    setup_logging()
    ensure_dirs()

    from productsim.data.dataset_builder import prepare_sft_data

    source_policies = {s.strip() for s in source.split(",")}
    n_train, n_val = prepare_sft_data(
        source_policies=source_policies,
        val_frac=val_frac,
        seed=seed,
        trajectories_dir=trajectories_dir,
        out_dir=out,
    )
    console.print(f"[green]SFT data prepared: {n_train} train, {n_val} val[/green]")
    console.print(f"  Output: {out}")


# ---------------------------------------------------------------------------
# train-sft
# ---------------------------------------------------------------------------
@app.command()
def train_sft(
    model: str = typer.Option("mlx-community/Llama-3.2-1B-Instruct-4bit", help="Base model name/path"),
    epochs: int = typer.Option(3, help="Training epochs"),
    batch_size: int = typer.Option(4, help="Batch size"),
    lr: float = typer.Option(1e-5, help="Learning rate"),
    backend: Optional[str] = typer.Option(None, help="Backend: 'mlx' (Apple Silicon) or 'trl' (CUDA). Auto-detects if not set."),
    data_dir: Path = typer.Option(Path("data/sft"), "--data-dir", help="SFT data directory (from prepare-sft)"),
    adapter_dir: Optional[Path] = typer.Option(None, "--adapter-dir", help="Output adapter directory"),
) -> None:
    """Fine-tune a local LLM on trajectory data using LoRA.

    Requires SFT data from `prepare-sft`. Auto-detects platform:
    mlx-lm on Apple Silicon, transformers+trl on CUDA.
    """
    setup_logging()
    ensure_dirs()

    import platform
    import subprocess
    import sys

    train_path = data_dir / "train.jsonl"
    if not train_path.exists():
        console.print(f"[red]SFT training data not found at {train_path}. Run prepare-sft first.[/red]")
        raise typer.Exit(1)

    # Auto-detect backend
    if backend is None:
        if platform.system() == "Darwin" and platform.machine() == "arm64":
            backend = "mlx"
        else:
            backend = "trl"

    if backend == "mlx":
        if adapter_dir is None:
            adapter_dir = Path("data/models/sft_adapter")

        console.print(f"[bold]SFT training (mlx-lm backend)[/bold]")
        console.print(f"  Model: {model}")
        console.print(f"  Data: {data_dir}")
        console.print(f"  Adapter: {adapter_dir}")

        # Compute iterations from epochs
        n_train = sum(1 for _ in open(train_path))
        iters = max(100, n_train * epochs // batch_size)

        try:
            t0 = time.time()
            subprocess.run(
                [
                    sys.executable, "-m", "mlx_lm.lora",
                    "--model", model,
                    "--train",
                    "--data", str(data_dir),
                    "--adapter-path", str(adapter_dir),
                    "--batch-size", str(batch_size),
                    "--num-layers", "8",
                    "--iters", str(iters),
                    "--learning-rate", str(lr),
                    "--val-batches", "10",
                    "--steps-per-report", "25",
                    "--steps-per-eval", "100",
                    "--save-every", "200",
                ],
                check=True,
            )
            console.print(f"[green]SFT training complete in {_elapsed(t0)}. Adapter: {adapter_dir}[/green]")
            console.print(f"  Evaluate with: uv run sim eval-all --sft-model {model} --sft-adapter {adapter_dir}")
        except FileNotFoundError:
            console.print("[red]mlx-lm not found. Install with: uv pip install 'productsim[sft-mlx]'[/red]")
            raise typer.Exit(1)
        except subprocess.CalledProcessError as e:
            console.print(f"[red]SFT training failed: {e}[/red]")
            raise typer.Exit(1)

    elif backend == "trl":
        if adapter_dir is None:
            adapter_dir = Path("data/models/sft_adapter_trl")

        console.print(f"[bold]SFT training (transformers+trl backend)[/bold]")
        console.print(f"  Model: {model}")
        console.print(f"  Data: {data_dir}")
        console.print(f"  Adapter: {adapter_dir}")

        try:
            t0 = time.time()
            subprocess.run(
                [
                    sys.executable, "scripts/run_sft_trl.py",
                    "--model", model,
                    "--data", str(data_dir),
                    "--output", str(adapter_dir),
                    "--epochs", str(epochs),
                    "--batch-size", str(batch_size),
                    "--lr", str(lr),
                ],
                check=True,
            )
            console.print(f"[green]SFT training complete in {_elapsed(t0)}. Adapter: {adapter_dir}[/green]")
            console.print(f"  Evaluate with: uv run sim eval-all --sft-model {model} --sft-adapter {adapter_dir}")
        except FileNotFoundError:
            console.print("[red]TRL script not found. Ensure scripts/run_sft_trl.py exists.[/red]")
            raise typer.Exit(1)
        except subprocess.CalledProcessError as e:
            console.print(f"[red]SFT training failed: {e}[/red]")
            raise typer.Exit(1)
    else:
        console.print(f"[red]Unknown backend: {backend}. Use 'mlx' or 'trl'.[/red]")
        raise typer.Exit(1)


# ---------------------------------------------------------------------------
# visualize
# ---------------------------------------------------------------------------
@app.command()
def visualize(
    trajectories_dir: Path = typer.Option(TRAJECTORIES_DIR, "--trajectories", help="Trajectories directory"),
    output_dir: Path = typer.Option(METRICS_DIR, "--output", help="Output directory for plots"),
    fmt: str = typer.Option("timeline,tree", "--format", help="Comma-separated: timeline, tree"),
    max_trajectories: int = typer.Option(6, "--max", help="Max trajectories to visualize"),
) -> None:
    """Generate trajectory visualizations (timeline charts and program tree graphs)."""
    setup_logging()
    ensure_dirs()

    from productsim.schemas.state import Trajectory

    traj_path = trajectories_dir / "trajectories.jsonl"
    if not traj_path.exists():
        console.print("[red]Trajectories not found. Run generate-trajectories first.[/red]")
        raise typer.Exit(1)

    trajectories = [
        Trajectory.model_validate_json(line)
        for line in traj_path.read_text().strip().split("\n")
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    formats = [f.strip() for f in fmt.split(",")]

    if "timeline" in formats:
        from productsim.viz.timeline import plot_trajectory_timeline

        # Group by policy, take first trajectory from each
        by_policy: dict[str, Trajectory] = {}
        for t in trajectories:
            if t.policy_name not in by_policy:
                by_policy[t.policy_name] = t

        selected = list(by_policy.values())[:max_trajectories]
        labels = [t.policy_name for t in selected]

        timeline_path = output_dir / "trajectory_timeline.png"
        plot_trajectory_timeline(selected, timeline_path, labels=labels)
        console.print(f"[green]Timeline saved to {timeline_path}[/green]")

    if "tree" in formats:
        from productsim.viz.tree import plot_multi_trajectory_tree

        # Group by product, overlay all policies for same product
        by_product: dict[str, list[Trajectory]] = {}
        for t in trajectories:
            by_product.setdefault(t.product_id, []).append(t)

        count = 0
        for product_id, prod_trajs in list(by_product.items())[:max_trajectories]:
            tree_path = output_dir / f"program_tree_{product_id[:8]}.png"
            try:
                plot_multi_trajectory_tree(
                    prod_trajs, tree_path,
                    labels=[t.policy_name for t in prod_trajs],
                )
                count += 1
            except Exception as e:
                console.print(f"[yellow]Could not render tree for {product_id[:8]}: {e}[/yellow]")

        console.print(f"[green]Generated {count} multi-trajectory tree plots in {output_dir}[/green]")


# ---------------------------------------------------------------------------
# dashboard
# ---------------------------------------------------------------------------
@app.command()
def dashboard(
    trajectories_dir: Path = typer.Option(TRAJECTORIES_DIR, "--trajectories", help="Trajectories directory"),
    port: int = typer.Option(8501, "--port", help="Streamlit server port (auto-increments if busy)"),
) -> None:
    """Launch interactive Streamlit dashboard for trajectory exploration."""
    import socket
    import subprocess
    import sys

    try:
        import streamlit  # noqa: F401
    except ImportError:
        console.print(r"[red]Streamlit not installed. Run: uv pip install 'productsim\[dashboard]'[/red]")
        raise typer.Exit(1)

    dashboard_path = Path(__file__).parent / "viz" / "dashboard.py"
    if not dashboard_path.exists():
        console.print(f"[red]Dashboard script not found at {dashboard_path}[/red]")
        raise typer.Exit(1)

    # Find available port
    actual_port = port
    for attempt in range(20):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("localhost", actual_port))
            break
        except OSError:
            if attempt == 0:
                console.print(f"[yellow]Port {actual_port} is busy, searching for available port...[/yellow]")
            actual_port += 1
    else:
        console.print("[red]Could not find an available port in range {port}-{port+19}.[/red]")
        raise typer.Exit(1)

    console.print(f"[green]Launching dashboard on port {actual_port}...[/green]")
    console.print(f"  Trajectories: {trajectories_dir}")
    console.print("  Press Ctrl+C to stop.")

    subprocess.run(
        [
            sys.executable, "-m", "streamlit", "run",
            str(dashboard_path),
            "--server.port", str(actual_port),
            "--", "--trajectories", str(trajectories_dir),
        ],
    )
