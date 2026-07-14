from __future__ import annotations

import numpy as np
import pyspiel
import pytest
from open_spiel.python import policy as openspiel_policy
from open_spiel.python.algorithms import exploitability

import strategic_bench.policies as policies_module
from strategic_bench.policies import (
    ARCHETYPE_NAMES,
    best_response_policy,
    copy_tabular_policy,
    expected_value,
    make_archetype_policy,
    max_safe_response_weight,
    max_safe_response_weights,
    mix_tabular_policies,
    policy_metrics,
    security_gap,
    semantic_action,
    solve_cfr_plus,
    worst_case_value,
)


def _assert_valid_tabular(policy: openspiel_policy.TabularPolicy) -> None:
    probabilities = policy.action_probability_array
    legal_mask = policy.legal_actions_mask.astype(bool)
    assert np.all(np.isfinite(probabilities))
    assert np.all(probabilities >= 0.0)
    assert np.allclose(probabilities[~legal_mask], 0.0)
    assert np.allclose(np.sum(probabilities, axis=1), 1.0)


def _state_with_semantics(
    policy: openspiel_policy.TabularPolicy,
    expected: set[str],
) -> pyspiel.State:
    for state in policy.states:
        semantics = {semantic_action(state, action) for action in state.legal_actions()}
        if semantics == expected:
            return state
    raise AssertionError(f"no state exposes semantic actions {sorted(expected)}")


@pytest.mark.parametrize(("game_name", "iterations"), [("kuhn_poker", 3), ("leduc_poker", 1)])
def test_cfr_plus_is_deterministic_and_returns_valid_policy(
    game_name: str,
    iterations: int,
) -> None:
    first = solve_cfr_plus(game_name, iterations)
    second = solve_cfr_plus(game_name, iterations)

    _assert_valid_tabular(first)
    assert np.array_equal(first.action_probability_array, second.action_probability_array)


def test_cfr_plus_improves_kuhn_nash_conv() -> None:
    game = pyspiel.load_game("kuhn_poker")
    uniform = openspiel_policy.TabularPolicy(game)
    equilibrium = solve_cfr_plus(game, 200)

    assert exploitability.nash_conv(game, equilibrium) < exploitability.nash_conv(game, uniform)


def test_copy_and_mix_are_independent_and_player_scoped() -> None:
    game = pyspiel.load_game("kuhn_poker")
    uniform = make_archetype_policy(game, "uniform")
    aggressive = make_archetype_policy(game, "aggressive")

    copied = copy_tabular_policy(uniform)
    copied.action_probability_array[0, 0] = 0.123
    assert uniform.action_probability_array[0, 0] == pytest.approx(0.5)

    mixed = mix_tabular_policies(uniform, aggressive, 0.25, player_id=0)
    for key in uniform.states_per_player[0]:
        expected = 0.75 * uniform.policy_for_key(key) + 0.25 * aggressive.policy_for_key(key)
        assert np.allclose(mixed.policy_for_key(key), expected)
    for key in uniform.states_per_player[1]:
        assert np.array_equal(mixed.policy_for_key(key), uniform.policy_for_key(key))

    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        mix_tabular_policies(uniform, aggressive, 1.01)


@pytest.mark.parametrize("game_name", ["kuhn_poker", "leduc_poker"])
def test_archetypes_follow_context_aware_action_semantics(game_name: str) -> None:
    game = pyspiel.load_game(game_name)
    policies = {name: make_archetype_policy(game, name) for name in ARCHETYPE_NAMES}
    opening = _state_with_semantics(policies["uniform"], {"check", "bet"})
    facing_wager = _state_with_semantics(
        policies["uniform"],
        {"fold", "call"} if game_name == "kuhn_poker" else {"fold", "call", "raise"},
    )

    opening_actions = {
        semantic_action(opening, action): action for action in opening.legal_actions()
    }
    aggressive_row = policies["aggressive"].action_probabilities(opening)
    passive_row = policies["passive"].action_probabilities(opening)
    assert aggressive_row[opening_actions["bet"]] > aggressive_row[opening_actions["check"]]
    assert passive_row[opening_actions["check"]] > passive_row[opening_actions["bet"]]

    wager_actions = {
        semantic_action(facing_wager, action): action for action in facing_wager.legal_actions()
    }
    loose_row = policies["loose"].action_probabilities(facing_wager)
    tight_row = policies["tight"].action_probabilities(facing_wager)
    assert loose_row[wager_actions["call"]] > loose_row[wager_actions["fold"]]
    assert tight_row[wager_actions["fold"]] > tight_row[wager_actions["call"]]

    uniform_row = policies["uniform"].action_probabilities(facing_wager)
    assert len(set(uniform_row.values())) == 1


@pytest.mark.parametrize("game_name", ["kuhn_poker", "leduc_poker"])
def test_tabular_best_response_is_pure_and_improves_value(game_name: str) -> None:
    game = pyspiel.load_game(game_name)
    opponent = make_archetype_policy(game, "aggressive")
    uniform = make_archetype_policy(game, "uniform")
    response = best_response_policy(game, opponent, player_id=0)

    for key in response.states_per_player[0]:
        row = response.policy_for_key(key)
        assert np.count_nonzero(row == 1.0) == 1
        assert np.count_nonzero(row) == 1
    for key in response.states_per_player[1]:
        assert np.array_equal(response.policy_for_key(key), opponent.policy_for_key(key))

    assert expected_value(game, response, 0, opponent) >= expected_value(
        game, uniform, 0, opponent
    )


def test_tabular_best_response_accepts_player_scoped_opponent_policy() -> None:
    game = pyspiel.load_game("kuhn_poker")
    full_opponent = make_archetype_policy(game, "loose")
    scoped_opponent = openspiel_policy.TabularPolicy(game, players=[1])
    for key in scoped_opponent.states_per_player[1]:
        scoped_opponent.policy_for_key(key)[:] = full_opponent.policy_for_key(key)

    scoped_response = best_response_policy(game, scoped_opponent, player_id=0)
    full_response = best_response_policy(game, full_opponent, player_id=0)

    assert np.array_equal(
        scoped_response.action_probability_array,
        full_response.action_probability_array,
    )


def test_exact_values_metrics_and_relative_security_gap() -> None:
    game = pyspiel.load_game("kuhn_poker")
    equilibrium = solve_cfr_plus(game, 100)
    opponent = make_archetype_policy(game, "passive")

    on_policy = expected_value(game, equilibrium, 0)
    assert on_policy == pytest.approx(-expected_value(game, equilibrium, 1), abs=1e-12)
    assert worst_case_value(game, equilibrium, 0) <= on_policy + 1e-12
    assert security_gap(game, equilibrium, 0, equilibrium) == 0.0

    metrics = policy_metrics(game, equilibrium, 0, equilibrium, opponent)
    assert metrics.expected_value == pytest.approx(expected_value(game, equilibrium, 0, opponent))
    assert metrics.worst_case_value == pytest.approx(worst_case_value(game, equilibrium, 0))
    assert metrics.security_gap == 0.0


def test_safe_response_audit_respects_risk_budget() -> None:
    game = pyspiel.load_game("kuhn_poker")
    equilibrium = solve_cfr_plus(game, 20)
    opponent = make_archetype_policy(game, "aggressive")
    response = best_response_policy(game, opponent, player_id=0)

    result = max_safe_response_weight(
        game,
        equilibrium,
        response,
        player_id=0,
        risk_budget=0.05,
        opponent_policy=opponent,
        tolerance=1e-4,
    )

    assert 0.0 < result.weight < 1.0
    assert result.response_weight == result.weight
    assert result.metrics.security_gap <= 0.05 + 1e-12
    assert result.metrics.expected_value == pytest.approx(
        expected_value(game, result.policy, 0, opponent)
    )

    unconstrained = max_safe_response_weight(
        game,
        equilibrium,
        response,
        player_id=0,
        risk_budget=10.0,
        opponent_policy=opponent,
    )
    assert unconstrained.weight == 1.0
    assert np.array_equal(
        unconstrained.policy.action_probability_array[:6],
        response.action_probability_array[:6],
    )


def test_kuhn_behavioral_response_path_has_non_monotone_security_gap() -> None:
    game = pyspiel.load_game("kuhn_poker")
    equilibrium = solve_cfr_plus(game, 200)
    opponent = openspiel_policy.TabularPolicy(game)
    pure_actions = (0, 0, 0, 0, 0, 1)
    for key, action in zip(opponent.states_per_player[1], pure_actions, strict=True):
        row = opponent.policy_for_key(key)
        row[:] = 0.0
        row[action] = 1.0
    response = best_response_policy(game, opponent, player_id=0)

    weight_08 = mix_tabular_policies(equilibrium, response, 0.8, player_id=0)
    gap_08 = security_gap(game, weight_08, 0, equilibrium)
    gap_10 = security_gap(game, response, 0, equilibrium)

    # This is an actual Kuhn CFR+ -> BR path, not a synthetic search fixture.
    assert gap_08 > gap_10 + 0.02


def test_safe_response_audit_finds_later_non_monotone_feasible_region(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    game = pyspiel.load_game("kuhn_poker")
    equilibrium = solve_cfr_plus(game, 20)
    opponent = make_archetype_policy(game, "aggressive")
    response = best_response_policy(game, opponent, player_id=0)

    key = next(
        key
        for key in equilibrium.states_per_player[0]
        if not np.allclose(equilibrium.policy_for_key(key), response.policy_for_key(key))
    )
    difference = response.policy_for_key(key) - equilibrium.policy_for_key(key)
    action = int(np.argmax(np.abs(difference)))

    def weight_of(candidate: openspiel_policy.Policy) -> float:
        assert isinstance(candidate, openspiel_policy.TabularPolicy)
        numerator = candidate.policy_for_key(key)[action] - equilibrium.policy_for_key(key)[action]
        return float(np.clip(numerator / difference[action], 0.0, 1.0))

    def synthetic_gap(weight: float) -> float:
        # Continuous, non-monotone, and with two disjoint feasible regions at
        # budget 0.06: one near zero and a later one around weight 0.7.
        return weight * (0.05 + 2.0 * (weight - 0.7) ** 2)

    def fake_worst_case_value(
        _game: object,
        candidate: openspiel_policy.Policy,
        _player_id: int,
    ) -> float:
        return -synthetic_gap(weight_of(candidate))

    assert synthetic_gap(0.25) > 0.06
    assert synthetic_gap(0.70) < 0.06
    assert synthetic_gap(1.00) > 0.06
    monkeypatch.setattr(policies_module, "worst_case_value", fake_worst_case_value)

    result = max_safe_response_weight(
        game,
        equilibrium,
        response,
        player_id=0,
        risk_budget=0.06,
        opponent_policy=opponent,
        audit_points=17,
        tolerance=1e-5,
    )

    assert 0.80 < result.weight < 0.82
    assert result.metrics.security_gap <= 0.06 + 1e-12


def test_batched_safe_responses_match_single_budget_kuhn_semantics() -> None:
    game = pyspiel.load_game("kuhn_poker")
    equilibrium = solve_cfr_plus(game, 200)
    opponent = openspiel_policy.TabularPolicy(game)
    pure_actions = (0, 0, 0, 0, 0, 1)
    for key, action in zip(opponent.states_per_player[1], pure_actions, strict=True):
        row = opponent.policy_for_key(key)
        row[:] = 0.0
        row[action] = 1.0
    response = best_response_policy(game, opponent, player_id=0)
    budgets = (0.01, 0.06, 0.20, 0.28)

    batched = max_safe_response_weights(
        game,
        equilibrium,
        response,
        player_id=0,
        risk_budgets=budgets,
        opponent_policy=opponent,
        audit_points=17,
        tolerance=1e-5,
    )

    assert list(batched) == list(budgets)
    for budget in budgets:
        single = max_safe_response_weight(
            game,
            equilibrium,
            response,
            player_id=0,
            risk_budget=budget,
            opponent_policy=opponent,
            audit_points=17,
            tolerance=1e-5,
        )
        result = batched[budget]
        assert result.weight == single.weight
        assert result.metrics == single.metrics
        assert np.array_equal(
            result.policy.action_probability_array,
            single.policy.action_probability_array,
        )
        assert result.metrics.security_gap <= budget + 1e-12

    # This budget accepts weight one even though an interior point is less safe,
    # exercising the endpoint shortcut on a genuinely non-monotone Kuhn path.
    assert batched[0.28].weight == 1.0


def test_batched_safe_responses_share_one_full_interval_audit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    game = pyspiel.load_game("kuhn_poker")
    equilibrium = solve_cfr_plus(game, 20)
    opponent = make_archetype_policy(game, "aggressive")
    response = best_response_policy(game, opponent, player_id=0)
    key = next(
        key
        for key in equilibrium.states_per_player[0]
        if not np.allclose(equilibrium.policy_for_key(key), response.policy_for_key(key))
    )
    difference = response.policy_for_key(key) - equilibrium.policy_for_key(key)
    action = int(np.argmax(np.abs(difference)))
    evaluated_weights: list[float] = []

    def fake_worst_case_value(
        _game: object,
        candidate: openspiel_policy.Policy,
        _player_id: int,
    ) -> float:
        assert isinstance(candidate, openspiel_policy.TabularPolicy)
        numerator = candidate.policy_for_key(key)[action] - equilibrium.policy_for_key(key)[
            action
        ]
        weight = float(np.clip(numerator / difference[action], 0.0, 1.0))
        evaluated_weights.append(weight)
        return -weight

    monkeypatch.setattr(policies_module, "worst_case_value", fake_worst_case_value)
    results = max_safe_response_weights(
        game,
        equilibrium,
        response,
        player_id=0,
        risk_budgets=(0.20, 0.40),
        opponent_policy=opponent,
        audit_points=5,
        tolerance=1.0,
    )

    # One baseline evaluation plus four non-zero grid points.  Per-budget
    # searches would repeat both the baseline and the full interval audit.
    assert len(evaluated_weights) == 5
    assert len({round(weight, 12) for weight in evaluated_weights}) == 5
    assert results[0.20].weight == 0.0
    assert results[0.40].weight == 0.25
    assert all(
        result.metrics.security_gap <= budget + 1e-12
        for budget, result in results.items()
    )


def test_batched_safe_response_budget_validation() -> None:
    game = pyspiel.load_game("kuhn_poker")
    equilibrium = solve_cfr_plus(game, 2)
    response = make_archetype_policy(game, "aggressive")

    with pytest.raises(TypeError, match="non-string sequence"):
        max_safe_response_weights(game, equilibrium, response, 0, 0.1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="non-string sequence"):
        max_safe_response_weights(game, equilibrium, response, 0, "0.1")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must not be empty"):
        max_safe_response_weights(game, equilibrium, response, 0, [])
    with pytest.raises(TypeError, match=r"risk_budgets\[0\]"):
        max_safe_response_weights(game, equilibrium, response, 0, [True])
    with pytest.raises(ValueError, match="finite and non-negative"):
        max_safe_response_weights(game, equilibrium, response, 0, [float("nan")])
    with pytest.raises(ValueError, match="duplicate normalized budget"):
        max_safe_response_weights(game, equilibrium, response, 0, [0, -0.0])
