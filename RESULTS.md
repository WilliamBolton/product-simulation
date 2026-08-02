# Results

Detailed evaluation results for ProductExperimentSim. Results are not committed to
this repository; regenerate with `sim generate-trajectories` followed by `sim eval-all`.

Mean reward on held-out products. `optimal` is a beam-search oracle and marks the
ceiling, not a competitor. This is a selected subset. The full 21-policy table,
with KPI, budget and behavioural diagnostics, is produced by `sim eval-all`.

| Policy | Mean reward | Kind |
|---|---|---|
| `optimal` (oracle ceiling) | 0.4979 | beam-search oracle |
| `irl_cql` | 0.3896 | offline, IRL-relabelled reward |
| `bc_optimal` | 0.3725 | offline, imitation |
| `informed_greedy` | 0.3117 | hand-coded baseline |
| `heuristic` | 0.3032 | hand-coded baseline |
| `cql` | 0.2809 | offline RL |
| `llm` | 0.2652 | prompted LLM |
| `iql` | 0.2289 | offline RL |
| `dqn` | 0.0084 | online RL |
| `random` | 0.0019 | baseline |
| `ppo` | -0.0002 | online RL |

Three findings stand out.

**IRL reward relabelling beat the hand-coded reward.** Relabelling the offline
dataset with a reward learned by inverse RL, then training the same CQL algorithm
on it, lifted mean reward from 0.281 (`cql`) to 0.390 (`irl_cql`) — closing roughly
half the gap to the oracle. The learned reward is not a reconstruction of the
hand-coded one: correlation is 0.374 and rank agreement 0.465. It is
a *different* reward that happens to shape better behaviour on this task.

**Online RL failed against the hand-coded reward, and the reward was the reason.**
Trained on the hand-coded reward, both online methods land near zero: `dqn` at
0.0084 and `ppo` at -0.0002, far below the 0.23-0.39 band the offline learned
methods occupy. DQN clears `random` (0.0019) by roughly 4x, but on this scale that
is still effectively no progress against an oracle ceiling of 0.4979. PPO is
genuinely degenerate: `avg_steps` 1.0 and `mean_final_revenue` 0.0, a policy that
halts after a single step.

The failure is not intrinsic to online learning, however. `irl_dqn` uses the same
online `DQNTrainer` ([`src/productsim/cli.py:1417`](src/productsim/cli.py)) with an
IRL-relabelled reward instead of the hand-coded one, and reaches **0.3403** — 7th of
21 policies, ahead of every offline method except the IRL and BC variants. So online
DQN recovers from 0.0084 to 0.3403 on the strength of the reward alone. `ppo` and
`irl_ppo` both collapse identically (-0.0002), so PPO's failure *is* algorithmic.
Read together with the first finding, the reward mattered more than whether learning
was online or offline.

**But "learned" is not the whole story.** The offline learned methods reached the
top of the range while online RL failed, yet the two hand-coded baselines are not
far behind them and beat several learned methods outright: `informed_greedy`
(0.3117) and `heuristic` (0.3032) both finish above `cql` (0.2809), `llm` (0.2652)
and `iql` (0.2289). Learning from demonstrations was necessary to reach the top of
the table, but it was not sufficient to beat a well-designed rule of thumb.

The evaluator records a `verification_pass_rate` per policy alongside the reward numbers above.

Caveats on the metrics themselves (low strategy coherence, deterministic
transitions, single active indication) are in
[ARCHITECTURE.md](ARCHITECTURE.md#known-limitations--future-work) under Known
Limitations / Future Work.
