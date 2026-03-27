# Clinical Mapping: Product Concepts to Clinical Trial Analogues

This document maps every concept in ProductExperimentSim to its clinical development analogue.

## Product Archetypes → Patient Populations

| Product Archetype | Clinical Analogue | Rationale |
|---|---|---|
| Growth SaaS | Orphan drug (small pop, high signal) | Small user base, clear signal, high per-user value |
| Mass Consumer | Large-population trial | High volume, noisy signal, broad demographics |
| Sticky Enterprise | Chronic disease program | Low churn, long engagement, high switching costs |
| Viral Mobile | Fast-recruiting trial | Rapid enrollment, high dropout, network effects |
| Regulated Fintech | Regulatory-heavy program | Compliance burden, slower iteration, audit requirements |

## Action Templates → Clinical Trial Types

| Template | Clinical Analogue | Stage | Rationale |
|---|---|---|---|
| `discovery_research` | Preclinical study | 0+ | Exploratory, low cost, foundational data |
| `pilot_ab_test` | Phase I trial | 0+ | Small-scale safety/feasibility test |
| `full_ab_test` | Phase II trial | 1+ | Powered efficacy study with control group |
| `scaled_rollout` | Phase III trial | 2+ | Large-scale confirmatory study |
| `pricing_experiment` | Dose-finding study | 1+ | Optimize "dose" (price) for best response |
| `retention_intervention` | Safety monitoring program | 0+ | Reduce adverse outcomes (churn) |
| `infrastructure_upgrade` | Manufacturing/CMC | 1+ | Platform readiness for scale |
| `market_expansion` | New indication / geographic expansion | 3+ | Extend to new populations |
| `feature_deep_dive` | Biomarker study | 1+ | Identify predictive subgroup features |
| `competitive_response` | Competitor trial response | 2+ | React to competitor data/approvals |
| `compliance_audit` | Regulatory filing | 2+ | Ensure regulatory compliance |
| `skip` | Watchful waiting | 0+ | Observe without intervention |

## KPI Mapping → Clinical Endpoints

| Product KPI | Clinical Analogue | Endpoint Type |
|---|---|---|
| `conversion_rate` | Response rate / efficacy | Primary endpoint |
| `churn_rate` | Dropout / adverse event rate | Safety signal |
| `revenue` | Market value / QALY impact | Commercial viability |
| `market_size` (mutable) | Patient population size (expanding/refining) | Recruitment / indication scope |
| `pop_benefit` | Quality-adjusted life years (QALY) impact | Population health outcome |
| `profit` | Net present value of program | Commercial viability (revenue - cost) |
| `time_to_market` (quarters used / limit) | Time to approval | Regulatory timeline |

## Stage Gates → Clinical Development Milestones

| Stage Transition | Gate Conditions | Clinical Analogue |
|---|---|---|
| Stage 0 → 1 | Policy decides (unconditional) | IND approval (sufficient preclinical signal) |
| Stage 1 → 2 | Policy decides (unconditional) | Phase I/II go decision (efficacy + safety) |
| Stage 2 → 3 | Policy decides (unconditional) | Phase II/III go decision (confirmed efficacy) |
| Stage 3 → 4 | Policy decides (unconditional) | NDA/BLA filing decision (efficacy + commercial) |

## Gate Decisions → DSMB/Sponsor Decisions

| Decision | Clinical Analogue | Reward Signal |
|---|---|---|
| `go` | Continue to next phase | Rewarded via revenue/pop_benefit at higher stage reach |
| `no_go` | Terminate program for futility | Evaluated by outcome: correct if profit didn't improve |
| `pivot` | Protocol amendment / new indication | Evaluated by outcome: correct if profit improved within 4 steps |

## Strategy Concepts → Protocol Design

| Product Concept | Clinical Analogue |
|---|---|
| `StrategyAction` | Protocol with amendments |
| `PlannedStep` | Planned study in development program |
| `future_plan` | Clinical development plan (CDP) |
| `StopCondition` | Pre-specified stopping rules (DSMB charter) |
| `StageGateDecision` | Go/no-go at phase transitions |
| `citations` | Source data verification (SDV) |
| Strategy coherence | Protocol adherence |

## Evaluation Metrics → Clinical Program Assessment

| Eval Metric | Clinical Analogue |
|---|---|
| `pct_conversion_improvement` | Efficacy improvement over natural history |
| `pct_churn_reduction` | Safety profile improvement |
| `mean_final_revenue` | Commercial value creation |
| `gate_accuracy` | Quality of phase transition decisions |
| `strategy_coherence` | Protocol adherence rate |
| `time_efficiency` | Development timeline efficiency |
| `action_diversity` | Breadth of evidence generated |
| `verification_pass_rate` | Data integrity / audit pass rate |
| `mean_pop_benefit` | Population health impact (QALY) |
| `mean_profit` | Program net present value |
| `indication_pivot_rate` | Rate of indication switching (therapeutic pivot) |
| `mean_indications_explored` | Breadth of therapeutic exploration |

## Evidence Documents → Clinical Trial Documents

| Doc Type | Clinical Analogue |
|---|---|
| `dashboard` | Clinical study report (CSR) |
| `executive_memo` | Investigator's brochure update |
| `analyst_note` | Statistical analysis plan (SAP) |
| `competitor_intel` | Competitive intelligence brief |
| `stage_gate_report` | DSMB report / interim analysis |
| `distractor` | Irrelevant literature / noise |

## Indication Branching → Therapeutic Indications

The indication branching feature directly maps to one of the most important aspects of drug development: a single drug molecule may be developed for multiple therapeutic indications, each with different efficacy profiles and patient populations.

| Product Concept | Clinical Analogue |
|---|---|
| Indication (1-4 per product) | Therapeutic indication (e.g., breast cancer, lung cancer) |
| Indication viability (hidden) | Drug-indication efficacy (discovered through trials) |
| Template subset per indication | Different trial designs needed per indication |
| `pivot_target_indication` | Switch development to alternative indication |
| Per-indication stage tracking | Independent clinical development programs per indication |
| KPI persistence across switches | Platform data (manufacturing, safety) transfers between indications |
| Low-viability indication | Failed indication (drug doesn't work for this disease) |
| Starting indication (arbitrary) | Initial therapeutic hypothesis |

**Clinical parallel**: A pharmaceutical company develops Drug X initially for rheumatoid arthritis (indication A). After Phase II shows poor efficacy, they pivot to psoriasis (indication B) where preclinical signals were stronger. Manufacturing data and safety profiles transfer, but efficacy must be re-established from earlier stages.

## Churn Constraint → Safety Thresholds

The per-area churn ceiling maps to acceptable adverse event rates in clinical development. Different therapeutic areas have different safety tolerances:

| Area Type | Churn Ceiling | Clinical Analogue |
|---|---|---|
| `sticky_enterprise` (chronic disease) | 6% | Chronic therapy — very low dropout tolerance |
| `regulated_fintech` (regulatory-heavy) | 10% | Moderate safety requirements |
| `growth_saas` (orphan drug) | 12% | Higher tolerance for rare diseases |
| `mass_consumer` (large population) | 24% | Larger population absorbs more variability |
| `viral_mobile` (fast trial) | 30% | High dropout expected in fast-recruiting trials |

## Learning Algorithms → Clinical Decision Support Training

| Algorithm | Clinical Analogue | Rationale |
|---|---|---|
| Behavior Cloning (BC) | Learning from historical CRO decisions | Supervised imitation of expert trajectories |
| Preference Learning (Bradley-Terry) | Expert preference elicitation | Pairwise comparison of development strategies |
| Offline RL (CQL/IQL/AWAC) | Learning from historical trial databases | Batch learning from logged decisions without new trials |
| Online RL (DQN/PPO) | Adaptive trial designs | Interactive learning by running simulated trials |
| Decision Transformer | Outcome-constrained protocol design | Sequence model conditioned on desired trial outcomes |
| Inverse RL | Inferring sponsor decision criteria | Learning latent reward function from expert behaviour |
| SFT (fine-tuned LLM) | Training decision support staff | Fine-tuning language model on expert rationales |

### Multi-Head Architecture → Multi-Output Clinical Decisions

All learned models produce 5 simultaneous outputs, mirroring the multi-faceted nature of clinical development decisions:

| Head | Clinical Analogue |
|---|---|
| Action (12-class template) | Which trial design to run next |
| Gate (3-class: go/no_go/pivot) | Phase transition decision |
| Plan length (scalar 0-3) | Timeline to next milestone |
| Indication pivot (4-class) | Which therapeutic indication to pursue |
| Stage pivot (5-class) | Which development stage to revert to on pivot |

## Limitations of the Analogy

1. **Regulatory complexity**: Real clinical trials involve FDA/EMA interactions, advisory committees, and legal requirements not modeled here.
2. **Patient safety**: The simulation treats "churn" as a KPI to optimize. In clinical trials, adverse events have ethical dimensions beyond optimization.
3. **Timeline**: Product quarters (3 months each) compress what are typically multi-year clinical phases.
4. **Sample size**: The simulation abstracts away statistical power calculations, enrollment challenges, and site management.
5. **Blinding**: A/B tests in product are unblinded by design; clinical trials require complex blinding protocols.
6. **Endpoint complexity**: Real clinical endpoints involve composite measures, surrogate endpoints, and biomarker hierarchies.
7. **Cost structure**: Template costs are simplified fractions; real clinical trial costs vary by orders of magnitude across phases and therapeutic areas.

## How to Read Evaluation Results in Clinical Terms

When reviewing evaluation output:

- **Conv Improve %**: How much did this development strategy improve the primary endpoint over baseline?
- **Churn Reduce %**: How much did safety signals improve (lower adverse event rates)?
- **Gate Accuracy**: Did the agent make correct phase transition decisions given the data?
- **Coherence**: Did the agent follow its own declared development plan?
- **Oracle vs. learned**: The oracle represents a sponsor with perfect knowledge of drug properties. Learned policies represent realistic decision-making under uncertainty.
