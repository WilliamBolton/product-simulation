"""Test LLM policy: unit tests with mocking, no real API calls."""

from __future__ import annotations

import json
from random import Random
from unittest.mock import MagicMock, patch

import pytest

from productsim.schemas.state import State
from productsim.sim.product_generator import generate_product
from productsim.sim.environment import Environment


@pytest.fixture
def state_and_docs():
    """Create a test state with docs."""
    hidden, brief = generate_product(seed=85)
    env = Environment()
    state = env.reset(hidden, brief, seed=85)
    docs = list(env.get_all_docs().values())
    return state, docs


def _mock_openai_client(response_json: str):
    """Create a mock OpenAI client that returns the given JSON."""
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = response_json
    mock_client.chat.completions.create.return_value = mock_response
    return mock_client


def test_llm_policy_parse_valid_response(state_and_docs):
    """Valid JSON response should produce correct StrategyAction."""
    state, docs = state_and_docs

    response = json.dumps({
        "current_step": {"template_id": "discovery_research", "rationale": "Start with research"},
        "gate_decision": None,
        "future_plan": [{"template_id": "pilot_ab_test", "rationale": "Then test"}],
        "stop_conditions": [
            {"metric": "churn_rate", "operator": ">", "threshold": 0.15, "action_if_triggered": "stop_program"}
        ],
    })

    with patch("productsim.policies.llm_policy.LLMPolicy.__init__", return_value=None):
        from productsim.policies.llm_policy import LLMPolicy
        policy = LLMPolicy.__new__(LLMPolicy)
        policy.name = "llm"
        policy._client = _mock_openai_client(response)
        policy._model = "gpt-5.2"
        policy._temperature = 0.3
        policy._max_retries = 1

        action = policy.select_action(state, docs, Random(0))

    assert action.current_step.template_id == "discovery_research"
    assert len(action.future_plan) == 1
    assert action.future_plan[0].template_id == "pilot_ab_test"
    assert len(action.stop_conditions) >= 1


def test_llm_policy_fallback_on_bad_json(state_and_docs):
    """Invalid JSON should fall back to skip action."""
    state, docs = state_and_docs

    with patch("productsim.policies.llm_policy.LLMPolicy.__init__", return_value=None):
        from productsim.policies.llm_policy import LLMPolicy
        policy = LLMPolicy.__new__(LLMPolicy)
        policy.name = "llm"
        policy._client = _mock_openai_client("not valid json {{{")
        policy._model = "gpt-5.2"
        policy._temperature = 0.3
        policy._max_retries = 1

        action = policy.select_action(state, docs, Random(0))

    assert action.current_step.template_id == "skip"
    assert action.current_step.rationale == "LLM fallback"


def test_llm_policy_validates_template_availability(state_and_docs):
    """Unavailable template should fall back to skip."""
    state, docs = state_and_docs

    response = json.dumps({
        "current_step": {"template_id": "market_expansion", "rationale": "Expand now"},
    })

    with patch("productsim.policies.llm_policy.LLMPolicy.__init__", return_value=None):
        from productsim.policies.llm_policy import LLMPolicy
        policy = LLMPolicy.__new__(LLMPolicy)
        policy.name = "llm"
        policy._client = _mock_openai_client(response)
        policy._model = "gpt-5.2"
        policy._temperature = 0.3
        policy._max_retries = 1

        action = policy.select_action(state, docs, Random(0))

    # market_expansion requires stage 3, so at stage 0 it should fall back
    if "market_expansion" not in state.program_tree.candidate_next_templates:
        assert action.current_step.template_id == "skip"


def test_llm_policy_prompt_contains_required_info(state_and_docs):
    """Verify the prompt includes essential information."""
    state, docs = state_and_docs

    with patch("productsim.policies.llm_policy.LLMPolicy.__init__", return_value=None):
        from productsim.policies.llm_policy import LLMPolicy
        policy = LLMPolicy.__new__(LLMPolicy)
        policy.name = "llm"

        prompt = policy._build_prompt(state, docs)

    assert state.brief.name in prompt
    assert state.brief.category in prompt
    assert "Conversion Rate:" in prompt
    assert "Churn Rate:" in prompt
    assert "Available Action Templates" in prompt
    assert "skip" in prompt
    assert "Stage Gate Info" in prompt


def test_llm_policy_gate_decision_parsing(state_and_docs):
    """Gate decisions should be correctly parsed from LLM output."""
    state, docs = state_and_docs

    response = json.dumps({
        "current_step": {"template_id": "skip", "rationale": "Wait"},
        "gate_decision": {"gate_id": "gate_0", "decision": "no_go", "rationale": "KPIs too low"},
        "future_plan": [],
        "stop_conditions": [],
    })

    with patch("productsim.policies.llm_policy.LLMPolicy.__init__", return_value=None):
        from productsim.policies.llm_policy import LLMPolicy
        policy = LLMPolicy.__new__(LLMPolicy)
        policy.name = "llm"
        policy._client = _mock_openai_client(response)
        policy._model = "gpt-5.2"
        policy._temperature = 0.3
        policy._max_retries = 1

        action = policy.select_action(state, docs, Random(0))

    assert action.gate_decision is not None
    assert action.gate_decision.decision == "no_go"
    assert action.gate_decision.gate_id == "gate_0"
