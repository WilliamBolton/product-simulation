# ProductExperimentSim v2 — Architecture

## Overview

A sequential decision environment for simulating product development programmes, structured as a Markov decision process. The system mirrors clinical trial development: a product progresses through stages, an agent runs experiments (actions), observes outcomes via evidence documents, and makes go/no-go/pivot decisions at stage gates.

The agent's goal is to maximise total profit and total population benefit over the programme lifetime. Speed to market is naturally rewarded — reaching later stages earlier means more quarters of revenue and benefit accumulation.

---

## Core Environment

**File**: `src/productsim/sim/environment.py`

### Reset / Step / Done Loop

- **Reset**: Initialises KPIs from `ProductHidden` (base_conversion, base_churn, market_size), sets budget from `ProductBrief.budget_limit`, builds the programme tree DAG, initialises all cumulative trackers to 0.
- **Step**: Takes a `StrategyAction`, computes KPI deltas via `compute_outcome()`, updates KPIs, applies the revenue formula, tracks cumulative metrics, processes gate decisions, enforces stop conditions, generates evidence documents, computes reward.
- **Done**: Episode ends when `current_quarter >= quarter_limit`, budget exhausted, no available actions, or `no_go` termination (from gate decision or triggered stop condition).

### Revenue Formula

```
revenue = base_price * market_size * stage_reach * conversion * competitor_factor
```

- `stage_reach`: Environment physics — `{0: 0.0, 1: 0.01, 2: 0.05, 3: 0.2, 4: 1.0}`. You cannot sell to the full market before launch.
- `competitor_factor`: Erodes over time via `max(0.1, 1.0 - competitor_threat * (quarter / quarter_limit) * 0.5)`. Decays sharply after `exclusivity_quarters` at stage 4.

### Cumulative Tracking

| KPI | Formula |
|-----|---------|
| `cumulative_revenue` | Sum of `revenue * duration_quarters` across all steps |
| `cumulative_cost` | `budget_limit - budget_remaining` |
| `profit` | `cumulative_revenue - cumulative_cost` |
| `pop_benefit` | `market_size * stage_reach * conversion` (instantaneous) |
| `cumulative_pop_benefit` | Sum of `pop_benefit * duration_quarters` (person-quarters of benefit) |

### Stop Condition Enforcement

The environment checks the policy's declared `StopCondition` objects against current KPIs after each step. If triggered with `action_if_triggered="stop_program"`, the episode terminates via `_no_go_issued = True`. The policy sets its own markers of success/failure — the environment does not impose fixed thresholds.

### Gate Decisions

Unconditional. `"go"` advances the stage, `"pivot"` drops back (or switches indication), `"no_go"` terminates. No fixed conditions gate advancement — the policy decides based on whatever criteria it chooses. This mirrors clinical development where the sponsor decides based on their own trial success criteria.

### Indication Branching

Each product has 1-4 **indications** (analogous to therapeutic indications in drug development). Each indication has:

- **Viability** (hidden, 0.0-1.0): How well actions work in this indication. Low viability dampens positive effects.
- **Template subset** (hidden): 5 core templates always available + 4-6 of 7 optional templates randomly assigned. Different indications have different strategic puzzles.

The agent starts on one indication. Pivoting with `pivot_target_indication` switches to a different indication, restoring that indication's previously saved stage. KPIs persist across switches (partial transferability). This creates meaningful strategic choices — some indications are dead ends while others are highly viable.

**Template Subsets:**
- Core (always available): `discovery_research`, `pilot_ab_test`, `retention_intervention`, `compliance_audit`, `skip`
- Optional (4-6 per indication from 7): `full_ab_test`, `scaled_rollout`, `pricing_experiment`, `infrastructure_upgrade`, `market_expansion`, `feature_deep_dive`, `competitive_response`

---

## Reward

**File**: `src/productsim/sim/outcome_model.py`

```python
reward = profit_delta / profit_normalizer + cumulative_pop_benefit_delta / pop_normalizer - churn_penalty
```

- `profit_normalizer = base_price * market_size * quarter_limit`
- `pop_normalizer = market_size * quarter_limit`
- `churn_penalty = churn_penalty_weight * max(0, (churn_rate - churn_ceiling) / churn_ceiling)`

### Churn Constraint

Each area type has a churn ceiling (2× the upper bound from area params). When churn exceeds the ceiling, a penalty is applied to the reward. This mirrors clinical trials where unacceptable side-effect levels disqualify a treatment.

| Area Type | Churn Ceiling |
|-----------|---------------|
| `sticky_enterprise` | 0.06 |
| `regulated_fintech` | 0.10 |
| `growth_saas` | 0.12 |
| `mass_consumer` | 0.24 |
| `viral_mobile` | 0.30 |

No stage weights, no gate rewards, no terminal bonuses. Speed to market is naturally rewarded: reaching stage 4 at quarter 6 vs 14 means 12 vs 4 quarters of high revenue and pop_benefit accumulating.

---

## Outcome Model

**File**: `src/productsim/sim/outcome_model.py`

`compute_outcome()` produces KPI deltas (conversion, churn, revenue, market_size) based on:

- **Diminishing returns**: `1 / (1 + 0.15 * num_actions_taken)` — repeated experiments have less effect
- **Area modifiers**: Each action template has per-area effectiveness multipliers
- **Segment uplift**: Hidden per-segment responsiveness values
- **Volatility noise**: Deterministic given RNG state, scaled by product `volatility`
- **Risk events**: Stochastic penalty (probability = `template.risk`) that reverses half of positive effects
- **Market delta**: `template.market_effect * diminishing * area_mod` — actions like `market_expansion` grow the addressable population

`revenue_delta` in the `Outcome` is only used for evidence document narratives, not for reward computation.

---

## Product Generation

**File**: `src/productsim/sim/product_generator.py`

Each product has:

- **Viability** (0.0-1.0): Controls how responsive the product is to experiments. Affects starting conversion and churn. ~20% unviable (0-0.3), ~60% moderate (0.3-0.7), ~20% strong (0.7-1.0). The policy sees only a coarse `scenario_difficulty` label ("easy"/"moderate"/"hard"). Product-level viability is independent of indication viabilities.
- **Indications** (1-4): Each product has multiple indications with different viabilities and template subsets. Distribution: 10% get 1, 40% get 2, 35% get 3, 15% get 4. At least one indication has viability >= 0.5.
- **Market size**: Total addressable population. Mutable KPI — starts at generation value per area type, then grows/shrinks based on actions (e.g., `market_expansion` +10%, `discovery_research` +2%). Clamped to minimum 1000.
- **Base price / ARPU**: Per-unit revenue, area-dependent.
- **Competitor threat** (0.0-1.0): How aggressively competitors erode revenue over time.
- **Exclusivity quarters** (4-12): How long before post-launch competitor erosion accelerates.
- **Area type**: One of `growth_saas`, `mass_consumer`, `sticky_enterprise`, `viral_mobile`, `regulated_fintech`. Determines correlated parameter ranges (conversion, churn, volatility, market size, price).

### Area Type Analogues

| Area Type | Clinical Analogue | Key Characteristics |
|-----------|------------------|---------------------|
| `growth_saas` | Orphan drug | Small population, high signal, low competition |
| `mass_consumer` | Large population trial | Large market, high churn, high competition |
| `sticky_enterprise` | Chronic disease programme | Tiny market, very high price, low volatility |
| `viral_mobile` | Fast-recruiting trial | Huge market, low price, high volatility |
| `regulated_fintech` | Regulatory-heavy programme | Medium market, moderate volatility |

---

## Programme Tree

**File**: `src/productsim/sim/program_graph.py`

A DAG with 5 stages:

```
Discovery (0) -> Prototype (1) -> Beta (2) -> Launch (3) -> Optimise (4)
```

Each stage has 2-3 experiment slots. Edges have `condition=None` — no fixed conditions. The tree tracks:

- `gate_history`: Which stages had go/no_go/pivot decisions
- `candidate_next_templates`: Available action templates for the current state (filtered by current indication's template subset)
- `current_indication`: Active indication name
- `indication_stages`: Per-indication highest stage reached
- `indication_gate_history`: Per-indication gate decision history

---

## Action Registry

**File**: `src/productsim/sim/action_registry.py`

12 action templates:

| Template | Category | Stage | Duration | Market Effect | Typical Effect |
|----------|----------|-------|----------|---------------|----------------|
| `discovery_research` | research | 0+ | 1Q | +0.02 | Conversion + churn reduction |
| `pilot_ab_test` | testing | 0+ | 1Q | +0.01 | Moderate conversion, low cost |
| `full_ab_test` | testing | 1+ | 2Q | +0.02 | Strong conversion, moderate risk |
| `scaled_rollout` | rollout | 2+ | 2Q | +0.05 | High conversion + revenue, high risk |
| `pricing_experiment` | pricing | 1+ | 1Q | +0.01 | Revenue impact, some risk |
| `retention_intervention` | retention | 0+ | 1Q | 0 | Reduces churn |
| `infrastructure_upgrade` | infrastructure | 1+ | 2Q | 0 | Churn reduction, moderate cost |
| `market_expansion` | expansion | 3+ | 2Q | +0.10 | Revenue + market growth, high cost |
| `feature_deep_dive` | analysis | 0+ | 1Q | +0.01 | Small conversion, low cost |
| `competitive_response` | competitive | 1+ | 1Q | +0.02 | Conversion + revenue, high risk |
| `compliance_audit` | compliance | 0+ | 1Q | 0 | Low cost, low risk |
| `skip` | skip | 0+ | 1Q | 0 | No effect, no cost |

Each template has per-area modifiers, cost (fraction of budget), risk probability, prerequisites, and stage requirements.

---

## Evidence Documents

**File**: `src/productsim/sim/evidence_generator.py`

Each step produces 2-5 evidence documents with character-offset tracking (`TextSpan` with `start`/`end` positions). This enables the verifier to check that policy citations reference actual spans in actual documents.

| Document Type | Frequency | Purpose |
|---------------|-----------|---------|
| Dashboard | Always | Authoritative KPI values — all numeric metrics with deltas |
| Executive memo | Always | Narrative with deltas, rationale, timeline context |
| Support digest | 70% | Qualitative churn signals, user sentiment |
| Competitor snippet | 50% | Market intelligence, competitor threat level |
| Stage gate report | At stage boundaries | KPI summary for gate decision evaluation |
| Distractor | 20% | Irrelevant numbers from another division — tests whether the policy ignores noise |

The probabilistic generation simulates real-world information availability — not every report arrives every period.

---

## Policies

### Baselines

| Policy | File | Access | Description |
|--------|------|--------|-------------|
| Random | `random_policy.py` | Brief only | Uniform random action selection |
| Heuristic | `heuristic_policy.py` | Brief + docs | Rule-based action selection + KPI-trend gate decisions |

### Informed Baselines

| Policy | File | Access | Description |
|--------|------|--------|-------------|
| Informed Greedy | `informed_greedy_policy.py` | Hidden + Brief | Simulates expected revenue/pop_benefit for each action, picks best one-step. Gate decisions computed by comparing expected value at current stage vs next stage. |
| Mixed | `mixed_policy.py` | Hidden + Brief | Randomly mixes random (30%), heuristic (50%), informed_greedy (20%) for diverse training data |
| Optimal | `optimal_policy.py` | Hidden + Brief | Beam search over full trajectory. Finds globally best path by exhaustive search. |

### Agent

| Policy | File | Access | Description |
|--------|------|--------|-------------|
| LLM | `llm_policy.py` | Brief + docs (text) | Prompt-based. Reads evidence documents and makes decisions from text via structured JSON output. |
| SFT | `sft_policy.py` | Brief + docs (text) | Fine-tuned local LLM via LoRA. Supports mlx-lm (Apple Silicon) and transformers (CUDA) backends. |

### Learned (trained from trajectories)

| Model | Training Data | Method |
|-------|---------------|--------|
| `bc` | Heuristic trajectories | Supervised learning (behavioural cloning) |
| `bc_greedy` | Informed greedy trajectories | Supervised learning (behavioural cloning) |
| `bc_optimal` | Optimal beam search trajectories | Supervised learning (behavioural cloning) |
| `bc_mix` | Informed greedy + optimal combined | Supervised learning (behavioural cloning) |
| `pref` | Pairwise preferences from trajectory pairs | Preference learning (reward model with gate head) |
| `cql` | All trajectories | Offline RL (Conservative Q-Learning) |
| `iql` | All trajectories | Offline RL (Implicit Q-Learning) |
| `awac` | All trajectories | Offline RL (Advantage-Weighted Actor-Critic) |
| `dqn` | Online interaction with environment | Online RL (DQN with epsilon-greedy exploration) |
| `ppo` | Online interaction with environment | Online RL (PPO with actor-critic and GAE) |
| `dt` | All trajectories (sliding windows) | Decision Transformer (return-conditioned sequence model) |
| `irl_reward` | Expert vs background trajectories | Inverse RL (Maximum entropy reward learning) |
| `irl_awac` | IRL-relabeled trajectories | AWAC on learned IRL reward |
| `irl_cql` | IRL-relabeled trajectories | CQL on learned IRL reward |
| `irl_iql` | IRL-relabeled trajectories | IQL on learned IRL reward |
| `irl_dqn` | Online with IRL reward | DQN on learned IRL reward |
| `irl_ppo` | Online with IRL reward | PPO on learned IRL reward |

---

## Training Pipeline

```bash
# 1. Generate products
uv run sim generate-products --n 200

# 2. Generate trajectories (heuristic, informed_greedy, mixed, random)
uv run sim generate-trajectories --policy all

# 3. Train all offline models (BC, Pref, CQL, IQL, AWAC, IRL)
uv run sim train-all

# 4. Train online models
uv run sim train-dqn
uv run sim train-ppo

# 5. Train Decision Transformer
uv run sim train-dt

# 6. Evaluate everything
uv run sim eval-all --optimal-n 40
```

### Pipeline Details

1. **generate-products**: Creates `n` products with `ProductHidden` + `ProductBrief` pairs. Deterministic from seed.
2. **generate-trajectories**: Runs policies on 80% of products (train split). Saves trajectories + test product IDs.
3. **train-all**: Trains offline models from trajectories:
   - BC models: supervised cross-entropy on action/gate/plan labels (4 variants)
   - Pref model: Bradley-Terry loss on trajectory pairs
   - CQL: Conservative Q-Learning with bootstrapping
   - IQL: Implicit Q-Learning with expectile regression
   - AWAC: Advantage-Weighted Actor-Critic
   - IRL: Maximum entropy reward learning + downstream IRL-AWAC, IRL-CQL, IRL-IQL
4. **train-dqn / train-ppo**: Online RL by interacting with the simulator. DQN uses epsilon-greedy with replay buffer; PPO uses actor-critic with GAE. Both support `--irl-reward` flag for IRL reward variant.
5. **train-dt**: Decision Transformer trained on sliding-window sequences from trajectories, conditioned on return-to-go.
6. **eval-all**: Evaluates all trained models + baselines + optionally optimal beam search on 20% test products.

---

## Evaluator

**File**: `src/productsim/eval/evaluator.py`

### Metrics

| Metric | Description |
|--------|-------------|
| `mean_reward` / `std_reward` | Trajectory reward statistics |
| `pct_conversion_improvement` | (final - start) / start for conversion_rate |
| `pct_churn_reduction` | (start - final) / start for churn_rate |
| `mean_final_revenue` | Mean final quarterly revenue (absolute) |
| `mean_final_market_size` | Mean final market size (addressable population) |
| `pct_budget_used` | Budget utilisation fraction |
| `avg_steps` / `avg_quarters_used` / `time_efficiency` | Time usage |
| `verification_pass_rate` | Fraction of steps with evidence citations |
| `action_diversity` | Fraction of 12 available action types used |
| `gate_accuracy` | Outcome-based: did gate decisions lead to profit improvement? |
| `strategy_coherence` | Did policies follow their own declared future plans? |
| `mean_pop_benefit` | Mean final instantaneous population benefit |
| `mean_profit` | Mean final profit (cumulative_revenue - cumulative_cost) |
| `indication_pivot_rate` | Fraction of trajectories with at least one indication switch |
| `mean_indications_explored` | Mean number of indications explored (stage > 0) per trajectory |

### Gate Accuracy

Outcome-based evaluation rather than checking against fixed conditions:
- **go**: Correct if profit improved within 2 subsequent steps
- **no_go**: Correct if final profit <= profit at decision point
- **pivot**: Correct if profit improved within 4 subsequent steps

---

## Verifier

**File**: `src/productsim/verifier.py`

Checks policy outputs for structural validity:

1. Valid action template ID and in candidate list
2. Budget sufficiency
3. Stage requirements met
4. Prerequisites satisfied
5. No incompatible actions
6. At least one citation to evidence
7. Quarter limit not exceeded
8. Future plan time feasibility
9. Stop conditions reference valid KPIs (`conversion_rate`, `churn_rate`, `revenue`, `market_size`, `pop_benefit`, `profit`)
10. Pivot target indication must be in `brief.indication_names`

No hardcoded threshold rules. The policy sets its own success/failure criteria via stop conditions.

---

## State Features

**File**: `src/productsim/training/features.py`

86-dimensional float vector:

| Features | Count | Description |
|----------|-------|-------------|
| KPIs | 3 | conversion, churn, revenue/1M |
| Time/budget | 3 | quarter fraction, budget fraction, quarter fraction |
| Category one-hot | 5 | saas, ecommerce, mobile_app, marketplace, fintech |
| Area type one-hot | 5 | growth_saas, mass_consumer, sticky_enterprise, viral_mobile, regulated_fintech |
| Metadata | 3 | num_segments, current_stage, actions_taken_fraction |
| Action history mask | 12 | Binary: which of 12 templates have been used |
| Gate history | 5 | Per-stage: 0=none, 0.5=go, 1.0=no_go/pivot |
| Market/benefit | 5 | market_size_growth_ratio, pop_benefit_penetration, profit, cumulative_revenue, cumulative_pop_benefit |
| Indication | 6 | current_indication_idx, num_indications, current_indication_stage, fraction_explored, best_indication_stage, num_switches |
| Padding | variable | Zero-padded to 86 |

---

## Visualisation

### Streamlit Dashboard

**File**: `src/productsim/viz/dashboard.py`

- Policy comparison summary table
- KPI comparison charts across policies
- Per-trajectory detail view with step-by-step KPIs, gate decisions, citations
- Evidence document viewer (expandable per step, shows full document text with type icons)

### Static Plots

- **Timeline**: `src/productsim/viz/timeline.py` — KPI trajectories over time
- **Programme Tree**: `src/productsim/viz/tree.py` — DAG visualisation of experiment path
- **Eval Comparison**: `src/productsim/eval/plotting.py` — Bar charts comparing policy metrics + training loss curves

---

## Key Design Decisions

1. **No fixed gate conditions**: The environment does not impose thresholds for stage advancement. Policies decide when to go/no-go/pivot based on their own criteria. This mirrors clinical development where sponsors set trial success criteria.

2. **Reward from outcomes only**: `reward = profit_delta/norm + cumulative_pop_benefit_delta/norm`. No handcrafted stage weights, gate bonuses, or coherence rewards. The optimal policy naturally discovers that speed to market and sustained benefit are valuable.

3. **Stop conditions enforced**: When a policy declares `stop_conditions` with `action_if_triggered="stop_program"`, the environment actually terminates the episode. Policies must set sensible thresholds.

4. **Stage reach as physics**: `_STAGE_REACH = {0: 0.0, 1: 0.01, 2: 0.05, 3: 0.2, 4: 1.0}` constrains how much of the market is accessible at each stage. Revenue is zero during discovery. This is not a reward hack — it's a physical constraint.

5. **Competitor erosion**: Revenue decays over time via `competitor_factor`. After `exclusivity_quarters` at stage 4, decay accelerates sharply. This creates natural urgency without artificial penalties.

6. **Evidence documents with character offsets**: Enables grounded citations — the verifier can check that policy citations reference exact spans in actual documents.

---

## Multi-Head Network Architecture

All learned models share a 5-head output pattern:

| Head | Output | Loss | Weight |
|------|--------|------|--------|
| Action | 12-class logits (template selection) | Cross-entropy (BC) / TD (Q-learning) | 1.0 |
| Gate | 3-class logits (go/no_go/pivot) | Cross-entropy | 0.5 |
| Plan | Scalar (future plan length 0-3) | MSE | 0.2 |
| Indication | 4-class logits (pivot target indication) | Cross-entropy | 0.3 |
| Stage Pivot | 5-class logits (target stage on pivot) | Cross-entropy | 0.3 |

The indication head predicts which indication to pivot to when the gate head predicts "pivot". At inference, the current indication is masked so pivot always selects a different indication. The stage pivot head predicts which stage to regress to on pivot; stage 0 is indication-independent (preclinical) and is never a valid pivot target. The RewardModel (preference learning) uses a 4-class gate (none/go/no_go/pivot) and returns indication logits via `forward_with_gate()`.

---

## Known Limitations / Future Work

- **Strategy coherence is low**: Most policies score near 0 on coherence because they don't strongly commit to their declared future plans. This is a diagnostic metric, not a reward component.
- **Stage pivot target learning**: Learned models predict stage pivot targets via a 5-class auxiliary head, trained on beam search data that explores all valid regression depths.
- **Deterministic simulator**: All transitions are deterministic given seed. This enables optimal beam search but means policies aren't tested on stochastic outcomes.
- **No concurrent programmes**: Only one indication is active at a time. The indication branching infrastructure is a stepping stone toward managing multiple indications simultaneously with shared budgets.

See [FUTURE_WORK.md](FUTURE_WORK.md) for planned extensions.
