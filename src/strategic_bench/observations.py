"""Seeded trajectory sampling for opponent-action observations.

Sampled hands are used only to learn an opponent model.  Evaluation elsewhere in
the benchmark is exact over the game tree, so this module deliberately keeps the
sampling contract small and reproducible.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import TypeAlias

import numpy as np
import pyspiel
from open_spiel.python import policy

from strategic_bench.core import ActionObservation


class ObservationMode(StrEnum):
    """Which sampled actions are visible to the observer."""

    FULL_AUDIT = "full-audit"
    SHOWDOWN_ONLY = "showdown-only"


PolicyCollection: TypeAlias = Mapping[int, policy.Policy] | Sequence[policy.Policy]


def collect_action_observations(
    game: pyspiel.Game,
    opponent_policy: policy.Policy | None = None,
    opponent_player: int = 1,
    num_hands: int = 1,
    seed: int = 0,
    mode: ObservationMode | str = ObservationMode.FULL_AUDIT,
    acting_policies: PolicyCollection | None = None,
) -> list[ActionObservation]:
    """Simulate hands and return actions taken by one player.

    Args:
        game: A sequential OpenSpiel game. Kuhn and Leduc poker are supported.
        opponent_policy: Policy to install for ``opponent_player``. If omitted,
            that player is also uniform random.
        opponent_player: Player whose actions should be recorded.
        num_hands: Number of independently dealt hands to simulate. This is not
            an observation-count budget: a hand may yield zero, one, or several
            observations.
        seed: Seed for a local NumPy generator used for both chance and policy
            actions.
        mode: ``"full-audit"`` records every opponent action. In
            ``"showdown-only"`` mode, all observations from a folded hand are
            discarded. The latter is an outcome-selected diagnostic sample;
            callers must use a visibility-conditioned likelihood before treating
            inference from it as Bayesian posterior estimation.
        acting_policies: Optional policies for all seats, as either a player-id
            mapping or a sequence in player order. Missing mapping entries use a
            uniform policy. ``opponent_policy`` takes precedence for the observed
            seat.

    Returns:
        Observations in hand order and, within a hand, action order.

    Raises:
        ValueError: If arguments or a policy distribution are invalid.
        NotImplementedError: If the game has simultaneous decision nodes.
    """

    _validate_game_and_arguments(game, opponent_player, num_hands)
    observation_mode = _coerce_mode(mode)
    policies = _resolve_policies(game, acting_policies)
    if opponent_policy is not None:
        policies[opponent_player] = opponent_policy

    rng = np.random.default_rng(seed)
    observations: list[ActionObservation] = []

    for _ in range(num_hands):
        state = game.new_initial_state()
        hand_observations: list[ActionObservation] = []
        previous_player_action: int | None = None
        folded = False

        while not state.is_terminal():
            if state.is_chance_node():
                state.apply_action(_sample_distribution(state.chance_outcomes(), rng, "chance"))
                continue
            if state.is_simultaneous_node():
                raise NotImplementedError("simultaneous decision nodes are not supported")

            acting_player = state.current_player()
            information_state = _information_state_string(state, acting_player)
            action_probabilities = policies[acting_player].action_probabilities(
                state, acting_player
            )
            legal_actions = state.legal_actions(acting_player)
            distribution = [
                (action, float(action_probabilities.get(action, 0.0))) for action in legal_actions
            ]
            action = _sample_distribution(distribution, rng, f"player {acting_player}")

            if acting_player == opponent_player:
                hand_observations.append(ActionObservation(information_state, action))

            if _is_fold(game, state, action, previous_player_action):
                folded = True
            previous_player_action = action
            state.apply_action(action)

        if observation_mode is ObservationMode.FULL_AUDIT or not folded:
            observations.extend(hand_observations)

    return observations


# A short alias makes experiment-runner call sites easier to read while retaining
# the more explicit public name above.
collect_observations = collect_action_observations


def _coerce_mode(mode: ObservationMode | str) -> ObservationMode:
    if isinstance(mode, ObservationMode):
        return mode
    aliases = {
        "full_audit": ObservationMode.FULL_AUDIT,
        "showdown_only": ObservationMode.SHOWDOWN_ONLY,
    }
    try:
        return aliases.get(mode, ObservationMode(mode))
    except ValueError as error:
        choices = ", ".join(item.value for item in ObservationMode)
        raise ValueError(f"unknown observation mode {mode!r}; expected one of {choices}") from error


def _validate_game_and_arguments(game: pyspiel.Game, opponent_player: int, num_hands: int) -> None:
    if game.num_players() < 2:
        raise ValueError("opponent observations require a game with at least two players")
    if not 0 <= opponent_player < game.num_players():
        raise ValueError(
            f"opponent_player must be in [0, {game.num_players() - 1}], got {opponent_player}"
        )
    if isinstance(num_hands, bool) or not isinstance(num_hands, int) or num_hands < 0:
        raise ValueError("num_hands must be a non-negative integer")


def _resolve_policies(
    game: pyspiel.Game, acting_policies: PolicyCollection | None
) -> list[policy.Policy]:
    uniform = policy.UniformRandomPolicy(game)
    resolved: list[policy.Policy] = [uniform for _ in range(game.num_players())]
    if acting_policies is None:
        return resolved

    if isinstance(acting_policies, Mapping):
        invalid_players = set(acting_policies).difference(range(game.num_players()))
        if invalid_players:
            raise ValueError(f"acting_policies contains invalid player ids: {invalid_players}")
        for player_id, player_policy in acting_policies.items():
            resolved[player_id] = player_policy
        return resolved

    supplied = list(acting_policies)
    if len(supplied) != game.num_players():
        raise ValueError(
            f"acting_policies must contain {game.num_players()} policies, got {len(supplied)}"
        )
    return supplied


def _sample_distribution(
    outcomes: Sequence[tuple[int, float]], rng: np.random.Generator, source: str
) -> int:
    if not outcomes:
        raise ValueError(f"{source} supplied an empty action distribution")

    # Sorting makes seeded samples independent of dictionary insertion order.
    ordered = sorted(outcomes, key=lambda outcome: outcome[0])
    actions = np.asarray([outcome[0] for outcome in ordered], dtype=np.int64)
    probabilities = np.asarray([outcome[1] for outcome in ordered], dtype=np.float64)
    if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0.0):
        raise ValueError(f"{source} supplied non-finite or negative probabilities")
    total = float(probabilities.sum())
    if total <= 0.0:
        raise ValueError(f"{source} assigned zero probability to every legal action")
    probabilities /= total
    return int(rng.choice(actions, p=probabilities))


def _information_state_string(state: pyspiel.State, player_id: int) -> str:
    game_type = state.get_game().get_type()
    if game_type.provides_information_state_string:
        return state.information_state_string(player_id)
    if game_type.provides_observation_string:
        return state.observation_string(player_id)
    raise ValueError("the game provides neither information-state nor observation strings")


def _is_fold(
    game: pyspiel.Game,
    state: pyspiel.State,
    action: int,
    previous_player_action: int | None,
) -> bool:
    game_name = game.get_type().short_name
    action_name = state.action_to_string(state.current_player(), action).casefold()

    if game_name == "leduc_poker":
        return action_name == "fold"
    if game_name == "kuhn_poker":
        # Kuhn labels action 0 as "Pass" both when checking and when folding.
        # It is a fold only when a bet was the preceding player action.
        return action_name == "pass" and previous_player_action == 1
    raise ValueError(f"showdown filtering is not defined for game {game_name!r}")
