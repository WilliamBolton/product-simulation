# Future Work

Planned extensions for ProductExperimentSim.

## Implemented

### LLM Preference Labeling ✅
Use a large language model (gpt-4o-mini) to generate pairwise preference labels. Implemented in `data/dataset_builder.py:build_llm_preference_pairs()`. CLI: `uv run sim generate-llm-preferences`. Train with: `uv run sim train-pref --llm-prefs data/trajectories/llm_preferences.jsonl`.

### Supervised Fine-Tuning (SFT) ✅
Fine-tune a small local LLM on optimal/informed_greedy trajectories using LoRA. Eliminates API dependency.
- Data prep: `scripts/prepare_sft_data.py` or `uv run sim prepare-sft`
- Training: `uv run sim train-sft` (auto-detects mlx on Apple Silicon, trl on CUDA)
- Also available as scripts: `scripts/run_sft_mlx.sh` (Apple Silicon) or `scripts/run_sft_trl.py` (Linux/CUDA)
- Policy: `SFTPolicy` in `policies/sft_policy.py` — supports mlx-lm and transformers backends
- Eval: `uv run sim eval-all --sft-model <model> --sft-adapter <adapter>`

### Decision Transformer ✅
Sequence model conditioned on return-to-go. Predicts action + gate + indication + stage_pivot + plan at each timestep using causal transformer.
- Network: `training/decision_transformer.py`
- Trainer: `training/dt_trainer.py` (converts trajectories to sliding-window sequences)
- Policy: `training/dt_policy.py` (maintains rolling context, auto-resets per episode)
- CLI: `uv run sim train-dt`, auto-detected in `eval-all`

### Online PPO ✅
Actor-critic with clipped surrogate, GAE advantage estimation, multi-head actor (BCNetwork). More stable than DQN for complex multi-component rewards.
- Trainer: `training/ppo_trainer.py`
- CLI: `uv run sim train-ppo`, auto-detected in `eval-all`

### AWAC (Advantage-Weighted Actor-Critic) ✅
Weights BC loss by exponentiated advantages. Uses BCNetwork as policy + ValueNetwork as critic. Naturally handles mixed-quality data.
- Trainer: `training/awac_trainer.py`
- CLI: `uv run sim train-offline-rl --algo awac`, auto-detected in `eval-all`

### Online DQN ✅
Uses MultiHeadQNetwork with replay buffer, epsilon-greedy exploration, and soft target updates.
- Trainer: `training/online_rl_trainer.py`
- CLI: `uv run sim train-dqn`

### Stage Pivot Target ✅
All learned models now have a `stage_pivot_head` (5-class) that predicts which stage to pivot to. Trained as auxiliary CE loss (weight 0.3). Stage 0 is indication-independent (preclinical); "go" at stage 0 enters an indication; pivots never target stage 0. Optimal beam search generates diverse training data by trying all valid stage targets.

### Indication Pivots ✅
All learned models have an `indication_head` that predicts which indication to pivot to. Trained as auxiliary CE loss (weight 0.3).

### Churn Constraint ✅
Per-area churn ceilings with soft penalty in `compute_reward()`.

### Indication Branching ✅
Products have 1-4 indications with different viabilities and template subsets. Stage 0 is indication-independent. Per-indication stage tracking and gate history.

### Inverse RL ✅
Maximum Entropy IRL learns reward function r_θ(s,a) from expert demonstrations. Two modes:
- **Optimal mode**: expert = beam search trajectories, background = everything else
- **Mixed mode**: expert = top K% by total reward (no labeled expert data needed)
- IRL reward model: `training/irl_reward.py`, trainer: `training/irl_trainer.py`
- Reward relabeling: `build_irl_dataset()` replaces hand-coded rewards with learned r_θ
- **Offline IRL policies**: AWAC, CQL, IQL all trainable on IRL-relabeled rewards (auto-included in `train-all`)
- **Online IRL policies**: DQN and PPO can use IRL reward via `--irl-reward` flag (e.g. `uv run sim train-dqn --irl-reward data/models/irl_reward.pt`)
- Comparison metrics: Pearson correlation, pairwise rank agreement, expert gap
- CLI: `uv run sim train-irl`, `uv run sim train-irl-awac`, auto-included in `train-all` and `eval-all`

### Interactive Visualization ✅
Scalable dashboard designed for 10+ policies:
- **Sidebar filters**: policy (with group quick-select), area, difficulty, indication count
- **Sortable comparison**: `st.dataframe()` with metric selector, ranking table, horizontal bar charts
- **Head-to-Head view**: side-by-side two-policy comparison on the same product (KPI timelines, diff metrics, stage progression)
- **Reward Comparison view**: hand-coded vs IRL reward scatter plots, per-policy breakdown, correlation analysis
- **Program tree detail panel**: select any step to see KPI snapshot, outcome deltas, gate decision, evidence docs
- **Eval plotting**: horizontal bar charts with consistent policy colours, grouped by baseline/offline/online/sequence

---

## Primary Future Work

### Noisy Greedy Policy (Imperfect Expert)
A configurable middle-ground policy between heuristic (rule-based, no hidden info) and informed_greedy (full hidden parameter access). The `informed_greedy` policy has access to ground-truth hidden parameters (viability, true effects); `noisy_greedy` would see these parameters corrupted with Gaussian noise, simulating experts with imperfect domain knowledge.
- **Tunable noise_std**: low noise = near-expert, high noise = near-random decisions
- Generate trajectories at multiple noise levels for a quality spectrum
- Most realistic analog for historical clinical development data (experienced but imperfect decision-makers)
- Useful for: BC training data quality experiments, IRL expert/background splits, understanding how data quality affects offline RL

### Stochastic Transitions (Simulator Noise)
The current simulator is fully deterministic. Adding noise would test robustness:
- **Noisy KPI deltas**: Gaussian noise on action outcomes (conversion improvement +/- sigma)
- **Outcome variance by archetype**: Higher variance for riskier archetypes (viral_mobile > sticky_enterprise)
- **Stochastic gate conditions**: Slightly randomize gate thresholds each episode
- **Robustness evaluation**: Train on deterministic, evaluate on stochastic (domain gap test)

### Concurrent Programmes
Extend from "one active indication at a time" to "multiple indications active simultaneously":
- Shared budget across active branches
- Portfolio optimization: which indications to pursue in parallel?
- Kill decisions become critical when resources are shared

### Formal Constrained MDP
Extend from soft churn penalty to hard constraints:
- Lagrangian relaxation or CPO
- Maximize revenue subject to safety thresholds (churn < X, market_size > Y)
- Different constraint sets per archetype

### Action Repetition Prevention
Currently policies (especially learned ones) can take the same action repeatedly, creating degenerate trajectories (e.g. `pilot_ab_test → pilot_ab_test → pilot_ab_test...`). This wastes budget and produces no new information.
- **Consecutive duplicate penalty**: Add a reward penalty or action masking when the same template_id is chosen N times in a row
- **Diminishing returns**: Scale down action effects when repeated (e.g. second `pilot_ab_test` gives 50% effect, third gives 25%)
- **History-aware masking**: Exclude recently-used templates from the candidate set for K steps
- **Training signal**: Add auxiliary loss penalizing low action diversity within a trajectory

### Reward Meta-Learning
Adapt reward weights per archetype or viability tier:
- Learn a reward weight predictor: `archetype + viability -> reward_weights`
- Enables policies that automatically adjust objectives based on product context

---

## Lower Priority

### Multi-Step Planning with MCTS
Use the deterministic simulator as a world model for Monte Carlo Tree Search. The Decision Transformer + SFT already cover multi-step planning. MCTS would add explicit tree search but with higher computational cost.

### Distractor Document Robustness
Evaluation-only concern: test how policies perform when distractor documents are increased. Measure citation precision/recall against ground-truth spans.

### Transfer to Clinical Trial Domain
Using `CLINICAL_MAPPING.md`, relabel the environment with clinical terminology. Separate project scope.

### LLM as Planning Oracle
Generate candidate strategies with LLM, evaluate with simulator. The existing LLM policy + SFT already cover this use case.
