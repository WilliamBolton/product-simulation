# ProductExperimentSim

A fully simulated sequential decision environment where products go through staged A/B testing development. Designed as a controllable testbed for agentic program-strategy systems before moving to real clinical/regulated domains.

## Quickstart

```bash
# Install (requires uv)
uv sync --all-extras

# Run the smallest vertical slice
uv run sim generate-products --n 20 --seed 0
uv run sim generate-trajectories --policy all --train-split 0.8 --seed 0
uv run sim verify-run
uv run sim train-bc --epochs 20 --seed 0
uv run sim eval-policy --model data/models/bc.pt --model-type bc --seed 0

# Visualize trajectories
uv run sim visualize --format timeline,tree

# Launch interactive dashboard
uv run sim dashboard

# Run tests
uv run pytest tests/ -v
```

## CLI Commands

| Command | Description |
|---|---|
| `sim generate-products --n 200 --seed 0` | Generate synthetic products with hidden latent params |
| `sim generate-trajectories --policy {random,heuristic,informed_greedy,mixed,llm,all}` | Roll out policies to create trajectory logs |
| `sim verify-run` | Check grounding and rule compliance of trajectories |
| `sim train-bc --epochs 50` | Behavior cloning on logged trajectories (multi-head) |
| `sim train-pref --epochs 50` | Pairwise preference model (Bradley-Terry with gate head) |
| `sim train-offline-rl --epochs 50 --algo {cql,iql,awac}` | Offline RL (CQL, IQL, or AWAC) |
| `sim train-dqn --episodes 500` | Online DQN with epsilon-greedy exploration |
| `sim train-ppo --episodes 500` | Online PPO with actor-critic and GAE |
| `sim train-dt --epochs 50` | Decision Transformer (return-conditioned sequence model) |
| `sim train-irl` | Maximum entropy IRL reward learning |
| `sim train-irl-awac` | AWAC policy on IRL-learned rewards |
| `sim train-all` | Train all offline models (BC variants + Pref + CQL + IQL + AWAC + IRL) |
| `sim generate-llm-preferences` | Generate pairwise preference labels via LLM |
| `sim prepare-sft` | Convert trajectories to SFT chat format |
| `sim train-sft` | Fine-tune local LLM with LoRA (mlx or trl backend) |
| `sim eval-policy --model <path> --model-type {bc,pref,cql,iql,dqn,ppo,awac,dt}` | Evaluate on held-out products with baseline comparison |
| `sim eval-all --optimal-n 40` | Evaluate all trained models + baselines + optimal beam search |
| `sim visualize --format timeline,tree` | Generate trajectory timeline + program tree plots |
| `sim dashboard` | Launch interactive Streamlit dashboard |

## Architecture

### Domain Model

Each **episode** represents a product going through staged development over 8-16 quarters:

1. **Products** have 5 archetypes (growth_saas, mass_consumer, sticky_enterprise, viral_mobile, regulated_fintech) with correlated latent parameters
2. A **ProgramTree** tracks experiments as nodes and go/no-go decisions as edges
3. At each step, the agent outputs a **StrategyAction**: current action + gate decision + future plan + stop conditions + citations
4. The simulator generates **evidence documents** with embedded numeric facts
5. The agent's action must include **citations** to evidence docs
6. A **verifier** checks grounding, rule compliance, gate validity, and strategy coherence

### Action Templates (12 total)

Organized across 11 categories: research, testing, rollout, pricing, retention, infrastructure, expansion, analysis, competitive, compliance, skip.

Each template has `archetype_modifiers` (effectiveness varies by product type), `duration_quarters` (1-4), and `rarity` (stochastic availability gate).

### Stage Gates

4 stage boundaries. No fixed conditions — the policy decides when to go/no-go/pivot based on its own criteria, mirroring clinical development where sponsors set trial success criteria.

### Learning Pipeline

All learned models use a multi-head architecture with 5 output heads: action selection + gate decision + plan length + indication pivot target + stage pivot target.

- **Behavior Cloning**: Multi-head supervised learning (4 BC variants: heuristic, greedy, optimal, mixed)
- **Preference Model**: Bradley-Terry loss with auxiliary gate + indication heads
- **Offline RL**: Conservative Q-Learning (CQL), Implicit Q-Learning (IQL), and AWAC
- **Online RL**: DQN with epsilon-greedy exploration; PPO with actor-critic and GAE
- **Decision Transformer**: Return-conditioned sequence model with causal attention
- **Inverse RL**: Maximum entropy IRL with downstream offline/online policy training
- **LLM Policy**: OpenAI API-based policy with structured JSON output
- **SFT Policy**: Fine-tuned local LLM via LoRA (mlx on Apple Silicon, trl on CUDA)

### Indication Branching

Each product has 1-4 indications with different hidden viabilities and template subsets. Low viability dampens positive action effects; different template subsets create different strategic puzzles per indication. Pivoting switches to a different indication, restoring its saved stage progress. This mirrors clinical development where a drug may fail for one indication but succeed for another.

### Outcome Model

Deterministic given seed. Key formulas incorporate area modifiers, diminishing returns, market dynamics, and per-indication viability multipliers:

```
conversion_delta = template.effect * diminishing * area_mod * (1+uplift) * responsiveness + noise
revenue = base_price * market_size * stage_reach * conversion * competitor_factor
reward = profit_delta / profit_normalizer + cumulative_pop_benefit_delta / pop_normalizer - churn_penalty
```

A per-area churn constraint penalizes policies that allow churn to exceed safe ceilings.

## Evidence Documents

Each step generates 2-5 docs using a `DocBuilder` that tracks character offsets:

- **Dashboard** (always): authoritative numeric KPIs and deltas
- **Exec Memo** (always): numbers + rationale text
- **Analyst Note** (70%): detailed analysis
- **Competitor Snippet** (50%): market context
- **Stage Gate Report** (at boundaries): gate conditions with MET/NOT MET labels
- **Distractor** (20%): irrelevant numbers from another product

All spans are recorded with exact `[start, end)` char offsets for citation verification.

## Visualization

Three visualization options:

1. **Timeline Chart**: Multi-panel matplotlib figure showing KPI evolution, stage progression bands, and action annotations per trajectory
2. **Program Tree Graph**: DAG visualization of the ProgramTree with stage-colored nodes, highlighted execution path, and gate decision markers (graphviz or matplotlib)
3. **Interactive Dashboard**: Streamlit app with step-by-step trajectory exploration, evidence citation highlighting, and multi-policy comparison

## Mapping to Clinical Development

See [CLINICAL_MAPPING.md](CLINICAL_MAPPING.md) for the complete concept-by-concept mapping.

| ProductExperimentSim | Clinical Setting |
|---|---|
| Product archetype | Patient population |
| Experiments / strategy actions | Clinical trials / protocol amendments |
| Evidence documents | Clinical study reports, investigator brochures |
| Stage gates (go/no-go/pivot) | Phase transition decisions (DSMB) |
| Action templates | Trial designs (Phase I-III) |
| Quarter-based time | Development timeline |
| Conversion rate | Efficacy / response rate |
| Churn rate | Safety / adverse event rate |
| Market size (mutable) | Patient population (expanding/refining) |

## Project Structure

```
src/productsim/
├── schemas/           # Pydantic data models
├── sim/               # Simulation engine
│   ├── action_registry.py    # 12 templates + rarity filter
│   ├── product_generator.py  # Archetype-correlated generation
│   ├── program_graph.py      # ProgramTree DAG with gate conditions
│   ├── outcome_model.py      # Outcome formulas + gate/coherence rewards
│   ├── evidence_generator.py # DocBuilder + doc types + stage gate reports
│   └── environment.py        # Quarter-based reset/step/is_done
├── policies/          # Random, Heuristic, Informed Greedy, Optimal, Mixed, LLM, SFT
├── data/              # Trajectory generation + dataset building
├── training/          # BC, Preference, CQL, IQL, AWAC, DQN, PPO, DT, IRL (PyTorch)
├── eval/              # Evaluation + plotting
├── viz/               # Timeline, tree, and dashboard visualizations
├── verifier.py        # Grounding + rule + gate + strategy checks
└── cli.py             # Typer CLI
```

## Dependencies

- Python >= 3.11
- Core: pydantic, typer, rich, torch, numpy, matplotlib
- Dev: pytest, pytest-cov
- Optional: graphviz (viz), openai (LLM policy), streamlit (dashboard)

## Future Work

See [FUTURE_WORK.md](FUTURE_WORK.md) for the full roadmap. Key planned extensions:
- Noisy greedy policy (imperfect expert with tunable noise)
- Stochastic transitions and robustness evaluation
- Concurrent programmes (multiple indications active simultaneously)
- Formal constrained MDP (Lagrangian relaxation)
- Action repetition prevention
- Multi-step planning with MCTS
- Transfer to clinical trial domain
