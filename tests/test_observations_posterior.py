"""Deterministic tests for trajectory observations and Bayesian type inference."""

from __future__ import annotations

import numpy as np
import pyspiel
import pytest
from open_spiel.python import policy

from strategic_bench.core import ActionObservation
from strategic_bench.observations import ObservationMode, collect_action_observations
from strategic_bench.posterior import FiniteTypePosterior


class _NamedActionPolicy(policy.Policy):
    """Choose the first preferred action name that is legal."""

    def __init__(self, game: pyspiel.Game, *preferred_names: str) -> None:
        super().__init__(game, list(range(game.num_players())))
        self.preferred_names = tuple(name.casefold() for name in preferred_names)

    def action_probabilities(
        self, state: pyspiel.State, player_id: int | None = None
    ) -> dict[int, float]:
        player_id = state.current_player() if player_id is None else player_id
        legal_actions = state.legal_actions(player_id)
        names = {
            action: state.action_to_string(player_id, action).casefold() for action in legal_actions
        }
        chosen = next(
            (
                action
                for preferred in self.preferred_names
                for action, name in names.items()
                if name == preferred
            ),
            legal_actions[0],
        )
        return {action: float(action == chosen) for action in legal_actions}


def _first_player_state(game: pyspiel.Game, player: int = 0) -> pyspiel.State:
    state = game.new_initial_state()
    while state.is_chance_node():
        state.apply_action(state.chance_outcomes()[0][0])
    assert state.current_player() == player
    return state


def test_seeded_collection_is_reproducible_and_num_hands_is_not_a_cap() -> None:
    game = pyspiel.load_game("kuhn_poker")

    first = collect_action_observations(game, num_hands=40, seed=812)
    second = collect_action_observations(game, num_hands=40, seed=812)
    different_seed = collect_action_observations(game, num_hands=40, seed=813)

    assert first == second
    assert first != different_seed
    assert len(first) >= 40  # player 1 can act twice in a Kuhn hand


def test_kuhn_showdown_only_discards_bet_then_pass_fold() -> None:
    game = pyspiel.load_game("kuhn_poker")
    always_bet = _NamedActionPolicy(game, "bet")
    always_pass = _NamedActionPolicy(game, "pass")
    policies = {0: always_bet, 1: always_pass}

    audited = collect_action_observations(
        game,
        opponent_player=1,
        num_hands=8,
        seed=7,
        mode=ObservationMode.FULL_AUDIT,
        acting_policies=policies,
    )
    showdown = collect_action_observations(
        game,
        opponent_player=1,
        num_hands=8,
        seed=7,
        mode=ObservationMode.SHOWDOWN_ONLY,
        acting_policies=policies,
    )

    assert len(audited) == 8
    assert {item.action for item in audited} == {0}
    assert showdown == []


def test_leduc_showdown_only_uses_fold_action() -> None:
    game = pyspiel.load_game("leduc_poker")
    always_raise = _NamedActionPolicy(game, "raise")
    always_fold = _NamedActionPolicy(game, "fold")

    audited = collect_action_observations(
        game,
        opponent_player=1,
        num_hands=6,
        seed=19,
        mode="full-audit",
        acting_policies={0: always_raise, 1: always_fold},
    )
    showdown = collect_action_observations(
        game,
        opponent_player=1,
        num_hands=6,
        seed=19,
        mode="showdown-only",
        acting_policies={0: always_raise, 1: always_fold},
    )

    assert len(audited) == 6
    assert {item.action for item in audited} == {0}  # Leduc's Fold action id
    assert showdown == []


def test_finite_type_bayes_update_and_mean_policy() -> None:
    game = pyspiel.load_game("kuhn_poker")
    state = _first_player_state(game)
    key = state.information_state_string(0)
    action_a, action_b = state.legal_actions()

    loose = policy.TabularPolicy(game)
    tight = policy.TabularPolicy(game)
    loose.policy_for_key(key)[[action_a, action_b]] = [0.8, 0.2]
    tight.policy_for_key(key)[[action_a, action_b]] = [0.2, 0.8]

    posterior = FiniteTypePosterior(
        game,
        {"loose": loose, "tight": tight},
        opponent_player=0,
        prior={"loose": 0.5, "tight": 0.5},
    ).update([ActionObservation(key, action_a)])

    assert posterior.probabilities == pytest.approx({"loose": 0.8, "tight": 0.2})
    assert posterior.num_observations == 1

    mean = posterior.mean_policy()
    assert mean.player_ids == [0]
    assert mean.policy_for_key(key)[action_a] == pytest.approx(0.68)
    assert mean.policy_for_key(key)[action_b] == pytest.approx(0.32)
    assert np.allclose(mean.action_probability_array.sum(axis=1), 1.0)


def test_batch_and_sequential_updates_match() -> None:
    game = pyspiel.load_game("kuhn_poker")
    state = _first_player_state(game)
    key = state.information_state_string(0)
    action_a, action_b = state.legal_actions()
    first_type = policy.TabularPolicy(game)
    second_type = policy.TabularPolicy(game)
    first_type.policy_for_key(key)[[action_a, action_b]] = [0.75, 0.25]
    second_type.policy_for_key(key)[[action_a, action_b]] = [0.25, 0.75]
    catalog = [first_type, second_type]
    observations = [ActionObservation(key, action_a), ActionObservation(key, action_b)]

    batch = FiniteTypePosterior(game, catalog).update(observations)
    sequential = FiniteTypePosterior(game, catalog)
    for observation in observations:
        sequential.update([observation])

    assert batch.weights == pytest.approx(sequential.weights)
    assert batch.weights == pytest.approx([0.5, 0.5])


def test_impossible_evidence_is_atomic() -> None:
    game = pyspiel.load_game("kuhn_poker")
    state = _first_player_state(game)
    key = state.information_state_string(0)
    action_a, action_b = state.legal_actions()
    deterministic = policy.TabularPolicy(game)
    deterministic.policy_for_key(key)[[action_a, action_b]] = [1.0, 0.0]
    posterior = FiniteTypePosterior(game, [deterministic])

    with pytest.raises(ValueError, match="zero likelihood"):
        posterior.update([ActionObservation(key, action_b)])

    assert posterior.weights == pytest.approx([1.0])
    assert posterior.num_observations == 0
