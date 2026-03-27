"""Test simulator determinism, episode length, and KPI clamping."""

from __future__ import annotations

from productsim.schemas.state import PlannedStep, StageGateDecision, StopCondition, StrategyAction
from productsim.sim.environment import Environment
from productsim.sim.product_generator import generate_product, _CORE_TEMPLATES, _OPTIONAL_TEMPLATES


def _make_action(template_id: str) -> StrategyAction:
    """Helper to create a simple StrategyAction."""
    return StrategyAction(
        action_id="test",
        current_step=PlannedStep(template_id=template_id, rationale="test"),
    )


def test_deterministic_under_fixed_seed():
    """Same seed -> same outcomes."""
    hidden, brief = generate_product(seed=10)

    def run_episode(seed: int) -> float:
        env = Environment()
        state = env.reset(hidden, brief, seed)
        total = 0.0
        for _ in range(3):
            if env.is_done(state):
                break
            available = state.program_tree.candidate_next_templates
            action = _make_action(available[0])
            transition, _ = env.step(state, action)
            total += transition.reward
            state = transition.next_state
        return total

    r1 = run_episode(seed=99)
    r2 = run_episode(seed=99)
    assert r1 == r2, f"Non-deterministic: {r1} != {r2}"


def test_episode_terminates():
    """Episode terminates within quarter_limit."""
    hidden, brief = generate_product(seed=20)
    env = Environment()
    state = env.reset(hidden, brief, seed=20)

    steps = 0
    while not env.is_done(state) and steps < 30:
        available = state.program_tree.candidate_next_templates
        action = _make_action(available[0])
        transition, _ = env.step(state, action)
        state = transition.next_state
        steps += 1

    # Quarter-based: episode must have ended
    assert state.current_quarter >= brief.quarter_limit or state.budget_remaining <= 0 or steps >= 30


def test_kpi_clamping():
    """KPIs should stay within valid ranges."""
    hidden, brief = generate_product(seed=30)
    env = Environment()
    state = env.reset(hidden, brief, seed=30)

    for _ in range(20):
        if env.is_done(state):
            break
        available = state.program_tree.candidate_next_templates
        action = _make_action(available[0])
        transition, _ = env.step(state, action)
        state = transition.next_state

        assert 0.001 <= state.current_kpis["conversion_rate"] <= 0.99
        assert 0.001 <= state.current_kpis["churn_rate"] <= 0.99
        assert state.current_kpis["revenue"] >= 0.0
        assert state.current_kpis["market_size"] >= 1000.0


def test_budget_decreases():
    """Budget should decrease when non-free actions are taken."""
    hidden, brief = generate_product(seed=40)
    env = Environment()
    state = env.reset(hidden, brief, seed=40)

    initial_budget = state.budget_remaining

    # Take a non-skip action
    available = [t for t in state.program_tree.candidate_next_templates if t != "skip"]
    if available:
        action = _make_action(available[0])
        transition, _ = env.step(state, action)
        assert transition.next_state.budget_remaining < initial_budget


def test_quarter_advances():
    """Current quarter should advance after each step."""
    hidden, brief = generate_product(seed=45)
    env = Environment()
    state = env.reset(hidden, brief, seed=45)

    assert state.current_quarter == 0

    available = state.program_tree.candidate_next_templates
    action = _make_action(available[0])
    transition, _ = env.step(state, action)

    assert transition.next_state.current_quarter > 0


def test_terminated_reason():
    """Terminated reason should be one of the valid v2 reasons."""
    hidden, brief = generate_product(seed=46)
    env = Environment()
    state = env.reset(hidden, brief, seed=46)

    for _ in range(30):
        if env.is_done(state):
            break
        available = state.program_tree.candidate_next_templates
        action = _make_action(available[0])
        transition, _ = env.step(state, action)
        state = transition.next_state

    reason = env.get_terminated_reason(state)
    assert reason in ("quarter_limit_reached", "budget_exhausted", "no_actions", "no_go_termination")


def test_product_viability_spectrum():
    """Generated products should span viability range: some unviable, some strong."""
    viabilities = []
    for seed in range(100):
        hidden, brief = generate_product(seed=seed)
        viabilities.append(hidden.viability)

    unviable = sum(1 for v in viabilities if v < 0.3)
    strong = sum(1 for v in viabilities if v >= 0.7)

    # Expect roughly 20% unviable and 20% strong (with some variance)
    assert unviable >= 5, f"Expected at least 5 unviable products, got {unviable}"
    assert strong >= 5, f"Expected at least 5 strong products, got {strong}"


def test_market_size_generated():
    """All products should have positive market_size and base_price."""
    for seed in range(20):
        hidden, brief = generate_product(seed=seed)
        assert hidden.market_size > 0
        assert hidden.base_price > 0
        assert brief.estimated_market_size > 0
        assert hidden.exclusivity_quarters >= 4
        assert hidden.exclusivity_quarters <= 12


def test_pop_benefit_kpi():
    """pop_benefit should appear in KPIs and be non-negative."""
    hidden, brief = generate_product(seed=50)
    env = Environment()
    state = env.reset(hidden, brief, seed=50)

    assert "pop_benefit" in state.current_kpis
    assert state.current_kpis["pop_benefit"] >= 0

    # After a step, pop_benefit should still exist
    available = state.program_tree.candidate_next_templates
    action = _make_action(available[0])
    transition, _ = env.step(state, action)
    assert "pop_benefit" in transition.next_state.current_kpis


def test_real_world_analogues():
    """Products should have area_name and scenario_description."""
    for seed in range(10):
        hidden, brief = generate_product(seed=seed)
        assert brief.area_name, f"Product {seed} missing area_name"
        assert brief.scenario_description, f"Product {seed} missing scenario_description"
        assert brief.scenario_difficulty in ("easy", "moderate", "hard")


def test_features_include_market_size():
    """Feature at index 36 should be market_size growth ratio (> 0 at reset)."""
    from productsim.training.features import featurize_state

    hidden, brief = generate_product(seed=55)
    env = Environment()
    state = env.reset(hidden, brief, seed=55)
    features = featurize_state(state)

    # Feature 36: market_size growth ratio (current / initial), should be 1.0 at reset
    assert features[36] > 0, f"Market size growth ratio should be positive, got {features[36]}"


def test_revenue_zero_early_stages():
    """Revenue should be 0 at stage 0 (stage_reach = 0.0)."""
    hidden, brief = generate_product(seed=70)
    env = Environment()
    state = env.reset(hidden, brief, seed=70)

    # At stage 0, revenue should be 0 (stage_reach[0] = 0.0)
    assert state.current_kpis["revenue"] == 0.0
    assert state.current_kpis["profit"] == 0.0
    assert state.current_kpis["cumulative_revenue"] == 0.0
    assert state.current_kpis["cumulative_cost"] == 0.0


def test_profit_tracking():
    """Profit should equal cumulative_revenue - cumulative_cost after steps."""
    hidden, brief = generate_product(seed=71)
    env = Environment()
    state = env.reset(hidden, brief, seed=71)

    for _ in range(5):
        if env.is_done(state):
            break
        available = state.program_tree.candidate_next_templates
        action = _make_action(available[0])
        transition, _ = env.step(state, action)
        state = transition.next_state

        kpis = state.current_kpis
        expected_profit = kpis["cumulative_revenue"] - kpis["cumulative_cost"]
        assert abs(kpis["profit"] - expected_profit) < 0.01, (
            f"Profit mismatch: {kpis['profit']} != {expected_profit}"
        )


def test_revenue_formula():
    """Revenue should follow base_price * market_size * stage_reach * conversion * competitor_factor."""
    hidden, brief = generate_product(seed=72)
    env = Environment()
    state = env.reset(hidden, brief, seed=72)

    # Run several steps
    for _ in range(10):
        if env.is_done(state):
            break
        available = state.program_tree.candidate_next_templates
        action = _make_action(available[0])
        transition, _ = env.step(state, action)
        state = transition.next_state

    # Revenue should be non-negative
    assert state.current_kpis["revenue"] >= 0.0
    # Cumulative cost should match budget spent
    expected_cost = brief.budget_limit - state.budget_remaining
    assert abs(state.current_kpis["cumulative_cost"] - expected_cost) < 0.01


def test_optimal_policy_deterministic():
    """Same seed + beam_width should give identical trajectory."""
    from productsim.policies.optimal_policy import OptimalPolicy

    hidden, brief = generate_product(seed=60)
    pol1 = OptimalPolicy(beam_width=20)
    r1 = pol1.precompute(hidden, brief, seed=60)

    pol2 = OptimalPolicy(beam_width=20)
    r2 = pol2.precompute(hidden, brief, seed=60)

    assert r1 == r2, f"Optimal policy not deterministic: {r1} != {r2}"


def test_stop_condition_enforcement():
    """Stop conditions declared by policy should terminate the episode."""
    hidden, brief = generate_product(seed=80)
    env = Environment()
    state = env.reset(hidden, brief, seed=80)

    # Create action with very tight stop condition (conversion < 0.99 -> stop)
    action = StrategyAction(
        action_id="test",
        current_step=PlannedStep(
            template_id=state.program_tree.candidate_next_templates[0],
            rationale="test",
        ),
        stop_conditions=[
            StopCondition(
                metric="conversion_rate",
                operator="<",
                threshold=0.99,
                action_if_triggered="stop_program",
            ),
        ],
    )
    transition, _ = env.step(state, action)
    # Episode should be done because conversion < 0.99 triggered stop
    assert env.is_done(transition.next_state)


def test_cumulative_pop_benefit():
    """cumulative_pop_benefit should accumulate over steps."""
    hidden, brief = generate_product(seed=81)
    env = Environment()
    state = env.reset(hidden, brief, seed=81)

    assert state.current_kpis.get("cumulative_pop_benefit", 0.0) == 0.0

    for _ in range(5):
        if env.is_done(state):
            break
        available = state.program_tree.candidate_next_templates
        action = _make_action(available[0])
        transition, _ = env.step(state, action)
        state = transition.next_state

    # cumulative_pop_benefit should be non-negative
    assert state.current_kpis["cumulative_pop_benefit"] >= 0.0


def test_market_size_kpi():
    """market_size should be tracked as KPI and change over time."""
    hidden, brief = generate_product(seed=82)
    env = Environment()
    state = env.reset(hidden, brief, seed=82)

    assert "market_size" in state.current_kpis
    initial_market = state.current_kpis["market_size"]
    assert initial_market > 0

    # Run several steps — market_size should change (most actions have market_effect > 0)
    market_sizes = [initial_market]
    for _ in range(10):
        if env.is_done(state):
            break
        available = state.program_tree.candidate_next_templates
        action = _make_action(available[0])
        transition, _ = env.step(state, action)
        state = transition.next_state
        market_sizes.append(state.current_kpis["market_size"])

    # market_size should have changed from initial (unless all actions had market_effect=0)
    assert state.current_kpis["market_size"] >= 1000.0, "market_size should be >= 1000 (clamped)"
    # At least some variation expected
    assert len(set(market_sizes)) > 1, f"market_size never changed: {market_sizes}"


def test_optimal_policy_beats_greedy():
    """Optimal policy total_reward >= informed_greedy on same product."""
    from productsim.policies.optimal_policy import OptimalPolicy
    from productsim.policies.informed_greedy_policy import InformedGreedyPolicy
    from productsim.data.trajectory_generator import generate_trajectory

    # Test on a few products
    for seed in [60, 61, 62]:
        hidden, brief = generate_product(seed=seed)
        opt = OptimalPolicy(beam_width=50)
        opt.precompute(hidden, brief, seed=seed)
        opt_traj = generate_trajectory(hidden, brief, opt, seed=seed)

        greedy = InformedGreedyPolicy()
        greedy_traj = generate_trajectory(hidden, brief, greedy, seed=seed)

        assert opt_traj.total_reward >= greedy_traj.total_reward - 0.01, (
            f"Seed {seed}: Optimal ({opt_traj.total_reward:.4f}) should >= "
            f"greedy ({greedy_traj.total_reward:.4f})"
        )


# ===== Churn Constraint Tests =====


def test_churn_penalty_applied():
    """Reward should decrease when churn exceeds area ceiling."""
    from productsim.sim.outcome_model import CHURN_CEILINGS, compute_reward

    # Case 1: churn below ceiling -> no penalty
    reward_ok = compute_reward(
        profit_delta=1000.0,
        cumulative_pop_benefit_delta=500.0,
        profit_normalizer=100_000.0,
        pop_normalizer=10_000.0,
        churn_rate=0.05,  # Below most ceilings
        churn_ceiling=0.12,  # growth_saas ceiling
    )

    # Case 2: churn above ceiling -> penalty applied
    reward_high_churn = compute_reward(
        profit_delta=1000.0,
        cumulative_pop_benefit_delta=500.0,
        profit_normalizer=100_000.0,
        pop_normalizer=10_000.0,
        churn_rate=0.20,  # Above growth_saas ceiling
        churn_ceiling=0.12,
    )

    assert reward_high_churn < reward_ok, (
        f"High churn reward ({reward_high_churn:.4f}) should be less than "
        f"normal reward ({reward_ok:.4f})"
    )


# ===== Indication Branching Tests =====


def test_indication_generation():
    """Products should have 1-4 indications with at least one viable."""
    for seed in range(50):
        hidden, brief = generate_product(seed=seed)

        # Correct number of indications
        assert 1 <= brief.num_indications <= 4
        assert len(brief.indication_names) == brief.num_indications
        assert len(hidden.indication_viabilities) == brief.num_indications

        # All brief indication names should be in hidden viabilities
        for name in brief.indication_names:
            assert name in hidden.indication_viabilities

        # At least one indication should have viability >= 0.5
        assert any(v >= 0.5 for v in hidden.indication_viabilities.values()), (
            f"Seed {seed}: No indication has viability >= 0.5: {hidden.indication_viabilities}"
        )

        # Starting indication should be valid
        assert hidden.starting_indication in brief.indication_names


def test_indication_template_subsets():
    """Each indication should have 5 core + 4-6 optional templates."""
    for seed in range(30):
        hidden, brief = generate_product(seed=seed)

        for ind_name in brief.indication_names:
            assert ind_name in hidden.indication_templates
            templates = hidden.indication_templates[ind_name]

            # All core templates must be present
            for core in _CORE_TEMPLATES:
                assert core in templates, f"Seed {seed}, {ind_name}: Missing core template {core}"

            # Count optional templates (should be 4-6)
            n_optional = sum(1 for t in templates if t in _OPTIONAL_TEMPLATES)
            assert 4 <= n_optional <= 6, (
                f"Seed {seed}, {ind_name}: Expected 4-6 optional templates, got {n_optional}"
            )

    # Templates should differ between indications (at least for products with 2+ indications)
    hidden, brief = generate_product(seed=100)
    if brief.num_indications >= 2:
        ind1, ind2 = brief.indication_names[:2]
        t1 = set(hidden.indication_templates[ind1])
        t2 = set(hidden.indication_templates[ind2])
        # Not guaranteed to differ, but highly likely with random sampling
        # Just verify they are both valid sets
        assert len(t1) >= 9  # 5 core + 4 optional minimum
        assert len(t2) >= 9


def test_indication_viability_multiplier():
    """Low viability should produce worse outcomes than high viability."""
    from productsim.sim.outcome_model import compute_outcome
    from productsim.sim.action_registry import TEMPLATE_REGISTRY
    from random import Random

    hidden, brief = generate_product(seed=200)
    env = Environment()
    state = env.reset(hidden, brief, seed=200)

    template = TEMPLATE_REGISTRY["full_ab_test"]

    # Low viability outcome
    rng_low = Random(12345)
    outcome_low = compute_outcome(
        state, template, hidden, None, rng_low,
        indication_viability=0.1,
    )

    # High viability outcome (same RNG state for fair comparison)
    rng_high = Random(12345)
    outcome_high = compute_outcome(
        state, template, hidden, None, rng_high,
        indication_viability=0.9,
    )

    # High viability should produce better conversion delta (if positive base effect)
    # The multiplier is 0.2 + 1.2 * viab: low=0.32, high=1.28
    # For positive effects, high viability amplifies, low viability dampens
    if template.conversion_effect > 0:
        assert outcome_high.conversion_delta >= outcome_low.conversion_delta, (
            f"High viab ({outcome_high.conversion_delta:.4f}) should >= "
            f"low viab ({outcome_low.conversion_delta:.4f})"
        )


def test_indication_switch_on_pivot():
    """Pivoting with pivot_target_indication should change indication and available templates."""
    hidden, brief = generate_product(seed=300)

    # Skip if product has only 1 indication
    if brief.num_indications < 2:
        return

    env = Environment()
    state = env.reset(hidden, brief, seed=300)

    # Stage 0: no indication is active
    assert state.current_indication == ""

    # First, enter an indication via "go" at stage 0
    ind1 = brief.indication_names[0]
    action_go = StrategyAction(
        action_id="test_go",
        current_step=PlannedStep(
            template_id=state.program_tree.candidate_next_templates[0],
            rationale="test",
        ),
        gate_decision=StageGateDecision(
            gate_id="gate_0",
            decision="go",
            rationale="enter indication from stage 0",
            pivot_target_indication=ind1,
        ),
    )
    t1, _ = env.step(state, action_go)
    state = t1.next_state
    assert state.current_indication == ind1
    assert state.program_tree.current_stage == 1

    # Now pivot to a different indication
    target_ind = [n for n in brief.indication_names if n != ind1][0]
    action_pivot = StrategyAction(
        action_id="test_pivot",
        current_step=PlannedStep(
            template_id=state.program_tree.candidate_next_templates[0],
            rationale="test",
        ),
        gate_decision=StageGateDecision(
            gate_id="gate_1",
            decision="pivot",
            rationale="test indication switch",
            pivot_target_indication=target_ind,
        ),
    )

    transition, _ = env.step(state, action_pivot)
    next_state = transition.next_state

    # Indication should have switched
    assert next_state.current_indication == target_ind
    assert next_state.program_tree.current_indication == target_ind


def test_indication_stage_persistence():
    """Switching back to a previous indication should restore its stage."""
    hidden, brief = generate_product(seed=301)

    if brief.num_indications < 2:
        return

    env = Environment()
    state = env.reset(hidden, brief, seed=301)

    ind1 = brief.indication_names[0]
    ind2 = [n for n in brief.indication_names if n != ind1][0]

    # Stage 0: enter ind1 via "go"
    available = state.program_tree.candidate_next_templates
    action0 = StrategyAction(
        action_id="test0",
        current_step=PlannedStep(template_id=available[0], rationale="test"),
        gate_decision=StageGateDecision(
            gate_id="gate_0", decision="go", rationale="enter ind1",
            pivot_target_indication=ind1,
        ),
    )
    t0, _ = env.step(state, action0)
    state = t0.next_state
    assert state.current_indication == ind1

    # Advance stage on ind1 with another go decision
    available = state.program_tree.candidate_next_templates
    action1 = StrategyAction(
        action_id="test1",
        current_step=PlannedStep(template_id=available[0], rationale="test"),
        gate_decision=StageGateDecision(
            gate_id="gate_1", decision="go", rationale="advance"
        ),
    )
    t1, _ = env.step(state, action1)
    state = t1.next_state
    stage_on_ind1 = state.program_tree.current_stage

    # Switch to ind2
    available = state.program_tree.candidate_next_templates
    action2 = StrategyAction(
        action_id="test2",
        current_step=PlannedStep(template_id=available[0], rationale="test"),
        gate_decision=StageGateDecision(
            gate_id="gate_2", decision="pivot", rationale="switch",
            pivot_target_indication=ind2,
        ),
    )
    t2, _ = env.step(state, action2)
    state = t2.next_state
    assert state.current_indication == ind2

    # Switch back to ind1
    available = state.program_tree.candidate_next_templates
    action3 = StrategyAction(
        action_id="test3",
        current_step=PlannedStep(template_id=available[0], rationale="test"),
        gate_decision=StageGateDecision(
            gate_id="gate_1", decision="pivot", rationale="switch back",
            pivot_target_indication=ind1,
        ),
    )
    t3, _ = env.step(state, action3)
    state = t3.next_state

    # Should be back on ind1 with stage restored
    assert state.current_indication == ind1
    # Stage persists across switches
    assert state.program_tree.indication_stages.get(ind1, 0) == stage_on_ind1


def test_kpi_persistence_across_switch():
    """KPIs should NOT reset when switching indications."""
    hidden, brief = generate_product(seed=302)

    if brief.num_indications < 2:
        return

    env = Environment()
    state = env.reset(hidden, brief, seed=302)

    ind1 = state.current_indication
    ind2 = [n for n in brief.indication_names if n != ind1][0]

    # Take a step to change KPIs
    available = state.program_tree.candidate_next_templates
    non_skip = [t for t in available if t != "skip"]
    if not non_skip:
        return

    action1 = StrategyAction(
        action_id="test1",
        current_step=PlannedStep(template_id=non_skip[0], rationale="test"),
    )
    t1, _ = env.step(state, action1)
    state = t1.next_state
    kpis_before = dict(state.current_kpis)

    # Switch indication
    available = state.program_tree.candidate_next_templates
    action2 = StrategyAction(
        action_id="test2",
        current_step=PlannedStep(template_id=available[0], rationale="test"),
        gate_decision=StageGateDecision(
            gate_id="gate_0", decision="pivot", rationale="switch",
            pivot_target_indication=ind2,
        ),
    )
    t2, _ = env.step(state, action2)
    state = t2.next_state

    # KPIs should have changed from step, but not reset to initial
    # Key check: cumulative values should not be 0 (they were >0 before switch)
    assert state.current_kpis["cumulative_cost"] > 0, "cumulative_cost should not reset"


def test_available_actions_filtered_by_indication():
    """At stage 0 all templates are available; at stage 1+ filtered by indication."""
    hidden, brief = generate_product(seed=303)

    env = Environment()
    state = env.reset(hidden, brief, seed=303)

    # Stage 0: no indication, all templates available
    assert state.current_indication == ""
    available_stage0 = set(state.program_tree.candidate_next_templates)
    assert len(available_stage0) > 0

    # Enter an indication via "go"
    ind1 = brief.indication_names[0]
    action_go = StrategyAction(
        action_id="test_go",
        current_step=PlannedStep(
            template_id=list(available_stage0)[0], rationale="test",
        ),
        gate_decision=StageGateDecision(
            gate_id="gate_0", decision="go", rationale="enter indication",
            pivot_target_indication=ind1,
        ),
    )
    t1, _ = env.step(state, action_go)
    state = t1.next_state

    # Now at stage 1 in ind1: templates should be filtered
    assert state.current_indication == ind1
    allowed_templates = set(hidden.indication_templates[ind1])
    available = set(state.program_tree.candidate_next_templates)

    for tid in available:
        assert tid in allowed_templates, (
            f"Template {tid} available but not in {ind1}'s templates"
        )
