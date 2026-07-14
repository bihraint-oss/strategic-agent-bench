"""Deterministic tabular policies and exact safety evaluation.

The benchmark deliberately keeps sampled play out of this module.  CFR+
training is deterministic, archetypes are constructed directly from semantic
action names, and every value is computed by traversing the OpenSpiel game
tree.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, TypeAlias

import numpy as np
import pyspiel
from open_spiel.python import policy as openspiel_policy
from open_spiel.python.algorithms import best_response, cfr, expected_game_score

from strategic_bench.core import PolicyMetrics

GameLike: TypeAlias = pyspiel.Game | str
Archetype: TypeAlias = Literal["aggressive", "passive", "loose", "tight", "uniform"]
SemanticAction: TypeAlias = Literal["fold", "check", "call", "bet", "raise", "other"]

ARCHETYPE_NAMES: tuple[Archetype, ...] = (
    "aggressive",
    "passive",
    "loose",
    "tight",
    "uniform",
)

_NUMERIC_TOLERANCE = 1e-12


@dataclass(frozen=True, slots=True)
class SafeResponseResult:
    """The largest risk-feasible point found on an equilibrium-to-BR path."""

    policy: openspiel_policy.TabularPolicy
    weight: float
    metrics: PolicyMetrics

    @property
    def response_weight(self) -> float:
        """Alias matching the normalized experiment output column."""

        return self.weight


def _resolve_game(game: GameLike) -> pyspiel.Game:
    if isinstance(game, str):
        return pyspiel.load_game(game)
    if not isinstance(game, pyspiel.Game):
        raise TypeError("game must be an OpenSpiel Game or a registered game name")
    return game


def _validate_player(game: pyspiel.Game, player_id: int) -> None:
    if isinstance(player_id, bool) or not isinstance(player_id, int):
        raise TypeError("player_id must be an integer")
    if not 0 <= player_id < game.num_players():
        raise ValueError(
            f"player_id must be in [0, {game.num_players() - 1}], got {player_id}"
        )


def _validate_policy_game(
    game: pyspiel.Game,
    policy: openspiel_policy.Policy,
    *,
    argument: str,
) -> None:
    if not isinstance(policy, openspiel_policy.Policy):
        raise TypeError(f"{argument} must implement OpenSpiel's Policy interface")
    if policy.game.to_string() != game.to_string():
        raise ValueError(
            f"{argument} belongs to {policy.game.to_string()}, not {game.to_string()}"
        )


def solve_cfr_plus(game: GameLike, iterations: int) -> openspiel_policy.TabularPolicy:
    """Solve a deterministic OpenSpiel CFR+ baseline.

    Args:
        game: An OpenSpiel game or registered game name.
        iterations: Number of full CFR+ updates.  Zero returns the solver's
            initial uniform average policy and is useful for smoke tests.

    Returns:
        An independent copy of the solver's average tabular policy.
    """

    resolved_game = _resolve_game(game)
    if isinstance(iterations, bool) or not isinstance(iterations, int):
        raise TypeError("iterations must be an integer")
    if iterations < 0:
        raise ValueError("iterations must be non-negative")

    solver = cfr.CFRPlusSolver(resolved_game)
    for _ in range(iterations):
        solver.evaluate_and_update_policy()
    return copy_tabular_policy(solver.average_policy())


def copy_tabular_policy(
    source: openspiel_policy.TabularPolicy,
) -> openspiel_policy.TabularPolicy:
    """Copy a tabular policy with an independent mutable probability table."""

    if not isinstance(source, openspiel_policy.TabularPolicy):
        raise TypeError("source must be an OpenSpiel TabularPolicy")

    result = copy.copy(source)
    result.action_probability_array = np.array(
        source.action_probability_array, dtype=float, copy=True
    )
    result.legal_actions_mask = np.array(source.legal_actions_mask, copy=True)
    result.state_lookup = dict(source.state_lookup)
    result.states_per_player = [list(states) for states in source.states_per_player]
    result.states = list(source.states)
    if source.state_in is not None:
        result.state_in = np.array(source.state_in, copy=True)
    return result


def _validate_compatible_tabular_policies(
    first: openspiel_policy.TabularPolicy,
    second: openspiel_policy.TabularPolicy,
) -> None:
    if not isinstance(first, openspiel_policy.TabularPolicy) or not isinstance(
        second, openspiel_policy.TabularPolicy
    ):
        raise TypeError("both policies must be OpenSpiel TabularPolicy instances")
    if first.game.to_string() != second.game.to_string():
        raise ValueError("policies must belong to the same game")
    if set(first.state_lookup) != set(second.state_lookup):
        raise ValueError("policies must cover the same information states")
    if first.action_probability_array.shape[1] != second.action_probability_array.shape[1]:
        raise ValueError("policies must use the same action space")

    for key, first_index in first.state_lookup.items():
        second_index = second.state_lookup[key]
        if not np.array_equal(
            first.legal_actions_mask[first_index], second.legal_actions_mask[second_index]
        ):
            raise ValueError(f"legal actions differ at information state {key!r}")


def mix_tabular_policies(
    first: openspiel_policy.TabularPolicy,
    second: openspiel_policy.TabularPolicy,
    weight: float,
    *,
    player_id: int | None = None,
) -> openspiel_policy.TabularPolicy:
    """Return the behavioral convex mixture ``(1-weight)*first + weight*second``.

    When ``player_id`` is supplied, only that player's information-state rows
    are mixed; all other rows remain equal to ``first``.  Policies are aligned
    by information-state key rather than relying on their internal row order.
    """

    _validate_compatible_tabular_policies(first, second)
    if not isinstance(weight, (int, float, np.floating)) or isinstance(weight, bool):
        raise TypeError("weight must be a real number")
    numeric_weight = float(weight)
    if not math.isfinite(numeric_weight) or not 0.0 <= numeric_weight <= 1.0:
        raise ValueError("weight must be finite and lie in [0, 1]")

    if player_id is None:
        keys = tuple(first.state_lookup)
    else:
        _validate_player(first.game, player_id)
        keys = tuple(first.states_per_player[player_id])

    result = copy_tabular_policy(first)
    for key in keys:
        result_index = result.state_lookup[key]
        first_index = first.state_lookup[key]
        second_index = second.state_lookup[key]
        result.action_probability_array[result_index] = (
            (1.0 - numeric_weight) * first.action_probability_array[first_index]
            + numeric_weight * second.action_probability_array[second_index]
        )
    return result


def _is_facing_wager(state: pyspiel.State) -> bool:
    action_names = {
        state.action_to_string(action).strip().casefold() for action in state.legal_actions()
    }
    if any("fold" in name for name in action_names):
        return True

    # Kuhn exposes the context-dependent pair as Pass/Bet.  In its stable
    # information-state notation a trailing ``b`` means this player is facing
    # a bet, so Pass means fold and Bet means call.
    if state.get_game().get_type().short_name == "kuhn_poker":
        information_state = state.information_state_string(state.current_player())
        return information_state.casefold().endswith("b")
    return False


def semantic_action(state: pyspiel.State, action: int) -> SemanticAction:
    """Map a legal poker action to a context-aware semantic action.

    OpenSpiel's Leduc actions are already named Fold/Call/Raise.  Kuhn uses
    Pass/Bet for both check/bet and fold/call, so this function resolves the
    meaning from whether the acting player currently faces a wager.
    """

    if action not in state.legal_actions():
        raise ValueError(f"action {action} is not legal at state {state.history_str()!r}")
    name = state.action_to_string(action).strip().casefold()

    if "fold" in name:
        return "fold"
    if "check" in name:
        return "check"
    if "call" in name:
        return "call" if _is_facing_wager(state) else "check"
    if "raise" in name:
        return "raise" if _is_facing_wager(state) else "bet"
    if "pass" in name:
        return "fold" if _is_facing_wager(state) else "check"
    if "bet" in name:
        return "call" if _is_facing_wager(state) else "bet"
    return "other"


_ARCHETYPE_SCORES: dict[str, dict[SemanticAction, float]] = {
    "aggressive": {
        "fold": -1.5,
        "check": -0.75,
        "call": 0.25,
        "bet": 1.0,
        "raise": 1.25,
        "other": 0.0,
    },
    "passive": {
        "fold": -0.25,
        "check": 1.0,
        "call": 1.0,
        "bet": -0.75,
        "raise": -1.0,
        "other": 0.0,
    },
    "loose": {
        "fold": -1.25,
        "check": 0.25,
        "call": 1.0,
        "bet": 0.5,
        "raise": 0.5,
        "other": 0.0,
    },
    "tight": {
        "fold": 1.25,
        "check": 1.0,
        "call": -1.0,
        "bet": -0.5,
        "raise": -0.75,
        "other": 0.0,
    },
}


def make_archetype_policy(
    game: GameLike,
    archetype: Archetype,
    *,
    strength: float = 1.2,
) -> openspiel_policy.TabularPolicy:
    """Construct a deterministic semantic poker archetype.

    ``strength`` scales fixed semantic-action scores before softmax.  A value
    of zero makes every archetype uniform, while larger values make its action
    preferences sharper.  No card/action ids are hard-coded.
    """

    resolved_game = _resolve_game(game)
    normalized_name = str(archetype).strip().casefold()
    if normalized_name not in ARCHETYPE_NAMES:
        names = ", ".join(ARCHETYPE_NAMES)
        raise ValueError(f"unknown archetype {archetype!r}; expected one of: {names}")
    if not isinstance(strength, (int, float, np.floating)) or isinstance(strength, bool):
        raise TypeError("strength must be a real number")
    numeric_strength = float(strength)
    if not math.isfinite(numeric_strength) or numeric_strength < 0.0:
        raise ValueError("strength must be finite and non-negative")

    result = openspiel_policy.TabularPolicy(resolved_game)
    for index in result.state_lookup.values():
        state = result.states[index]
        legal_actions = state.legal_actions()
        row = result.action_probability_array[index]
        row[:] = 0.0

        if normalized_name == "uniform" or numeric_strength == 0.0:
            row[legal_actions] = 1.0 / len(legal_actions)
            continue

        score_table = _ARCHETYPE_SCORES[normalized_name]
        logits = np.array(
            [
                numeric_strength * score_table[semantic_action(state, action)]
                for action in legal_actions
            ],
            dtype=float,
        )
        logits -= float(np.max(logits))
        probabilities = np.exp(logits)
        probabilities /= float(np.sum(probabilities))
        row[legal_actions] = probabilities

    return result


def best_response_policy(
    game: GameLike,
    opponent_policy: openspiel_policy.TabularPolicy,
    player_id: int,
) -> openspiel_policy.TabularPolicy:
    """Return a full tabular profile with ``player_id`` set to an exact BR.

    Non-responding players' rows are copied unchanged from ``opponent_policy``.
    A policy containing only those players' rows is accepted, which lets this
    function consume a player-scoped posterior mean directly.  OpenSpiel's
    pure best-response tie breaking is deterministic.
    """

    resolved_game = _resolve_game(game)
    _validate_player(resolved_game, player_id)
    _validate_policy_game(resolved_game, opponent_policy, argument="opponent_policy")
    if not isinstance(opponent_policy, openspiel_policy.TabularPolicy):
        raise TypeError("opponent_policy must be an OpenSpiel TabularPolicy")

    result = openspiel_policy.TabularPolicy(resolved_game)
    for other_player in range(resolved_game.num_players()):
        if other_player == player_id:
            continue
        for key in result.states_per_player[other_player]:
            if key not in opponent_policy.state_lookup:
                raise ValueError(
                    "opponent_policy does not cover non-responding information "
                    f"state {key!r}"
                )
            result.policy_for_key(key)[:] = opponent_policy.policy_for_key(key)

    response = best_response.BestResponsePolicy(resolved_game, player_id, result)
    for key in result.states_per_player[player_id]:
        row = result.policy_for_key(key)
        row[:] = 0.0
        row[response.best_response_action(key)] = 1.0
    return result


def expected_value(
    game: GameLike,
    player_policy: openspiel_policy.Policy,
    player_id: int,
    opponent_policy: openspiel_policy.Policy | None = None,
) -> float:
    """Compute exact expected value for one player by full-tree traversal.

    If ``opponent_policy`` is supplied, that policy is used for every other
    seat and ``player_policy`` only for ``player_id``.  If it is omitted, the
    same joint policy is used for every seat.
    """

    resolved_game = _resolve_game(game)
    _validate_player(resolved_game, player_id)
    _validate_policy_game(resolved_game, player_policy, argument="player_policy")
    if opponent_policy is None:
        opponent_policy = player_policy
    else:
        _validate_policy_game(resolved_game, opponent_policy, argument="opponent_policy")

    policies: list[openspiel_policy.Policy] = [
        opponent_policy for _ in range(resolved_game.num_players())
    ]
    policies[player_id] = player_policy
    values = expected_game_score.policy_value(resolved_game.new_initial_state(), policies)
    return float(values[player_id])


def worst_case_value(
    game: GameLike,
    player_policy: openspiel_policy.Policy,
    player_id: int,
) -> float:
    """Compute a player's exact value against an unrestricted best response."""

    resolved_game = _resolve_game(game)
    _validate_player(resolved_game, player_id)
    _validate_policy_game(resolved_game, player_policy, argument="player_policy")
    if resolved_game.num_players() != 2:
        raise ValueError("worst_case_value currently requires a two-player game")

    opponent_id = 1 - player_id
    response = best_response.BestResponsePolicy(
        resolved_game,
        opponent_id,
        player_policy,
    )
    policies: list[openspiel_policy.Policy] = [player_policy, player_policy]
    policies[opponent_id] = response
    values = expected_game_score.policy_value(resolved_game.new_initial_state(), policies)
    return float(values[player_id])


def security_gap(
    game: GameLike,
    player_policy: openspiel_policy.Policy,
    player_id: int,
    equilibrium_policy: openspiel_policy.Policy,
) -> float:
    """Return added worst-case loss relative to the supplied CFR+ baseline.

    Formally this is ``max(0, WC(equilibrium) - WC(player_policy))``.  Using
    the approximate baseline's own worst-case value makes weight zero exactly
    feasible and avoids silently charging the safe-response method for the
    finite-iteration residual exploitability of CFR+.
    """

    baseline_value = worst_case_value(game, equilibrium_policy, player_id)
    candidate_value = worst_case_value(game, player_policy, player_id)
    return max(0.0, baseline_value - candidate_value)


def policy_metrics(
    game: GameLike,
    player_policy: openspiel_policy.Policy,
    player_id: int,
    equilibrium_policy: openspiel_policy.Policy,
    opponent_policy: openspiel_policy.Policy | None = None,
) -> PolicyMetrics:
    """Compute exact expected value, worst-case value, and relative safety gap."""

    baseline_worst_case = worst_case_value(game, equilibrium_policy, player_id)
    candidate_worst_case = worst_case_value(game, player_policy, player_id)
    return PolicyMetrics(
        expected_value=expected_value(game, player_policy, player_id, opponent_policy),
        worst_case_value=candidate_worst_case,
        security_gap=max(0.0, baseline_worst_case - candidate_worst_case),
    )


def max_safe_response_weights(
    game: GameLike,
    equilibrium_policy: openspiel_policy.TabularPolicy,
    response_policy: openspiel_policy.TabularPolicy,
    player_id: int,
    risk_budgets: Sequence[float],
    opponent_policy: openspiel_policy.Policy | None = None,
    *,
    audit_points: int = 17,
    tolerance: float = 1e-4,
    max_iterations: int = 64,
) -> dict[float, SafeResponseResult]:
    """Find the largest audited safe mixture for each risk budget.

    The path is a behavioral mixture of only ``player_id``'s rows.  Feasibility
    is defined by :func:`security_gap`.  ``response_policy`` is also the default
    evaluation opponent because a tabular best response retains the modeled
    opponent's rows; callers may override it explicitly.

    A row-wise behavioral mixture can visit several of one player's information
    states on one trajectory.  Its terminal reach probabilities are therefore
    polynomials (not affine functions) of ``weight``.  The worst-case value is
    a lower envelope of such polynomials, so the security gap is not generally
    monotone.  This routine consequently audits one uniform grid over the
    entire interval, shares its exact gap cache across all budgets, and refines
    every observed feasible-to-infeasible transition for each budget.  It
    never returns an unevaluated or infeasible point.  The returned dictionary
    preserves input order and is keyed by the normalized ``float`` budgets;
    duplicate normalized budgets are rejected.

    The grid spacing is ``1 / (audit_points - 1)``.  Every connected feasible
    interval wider than that spacing contains an audited point; a narrower
    interval (or an isolated feasible point) can be missed by any finite grid.
    The final feasible/infeasible bracket around each detected right boundary
    is at most ``max(tolerance, spacing / 2**max_iterations)`` wide.  Thus
    safety is exact up to the numerical value comparison tolerance, while
    global maximality is an audit-resolution approximation rather than a
    monotonicity claim.  When weight one is feasible for every budget, the
    endpoint shortcut avoids the otherwise unnecessary full grid audit.
    """

    resolved_game = _resolve_game(game)
    _validate_player(resolved_game, player_id)
    _validate_compatible_tabular_policies(equilibrium_policy, response_policy)
    _validate_policy_game(resolved_game, equilibrium_policy, argument="equilibrium_policy")
    _validate_policy_game(resolved_game, response_policy, argument="response_policy")

    if isinstance(risk_budgets, (str, bytes)) or not isinstance(
        risk_budgets, Sequence
    ):
        raise TypeError("risk_budgets must be a non-string sequence")
    if not risk_budgets:
        raise ValueError("risk_budgets must not be empty")

    numeric_budgets: list[float] = []
    seen_budgets: set[float] = set()
    for index, risk_budget in enumerate(risk_budgets):
        if not isinstance(risk_budget, (int, float, np.floating)) or isinstance(
            risk_budget, bool
        ):
            raise TypeError(f"risk_budgets[{index}] must be a real number")
        numeric_budget = float(risk_budget)
        if not math.isfinite(numeric_budget) or numeric_budget < 0.0:
            raise ValueError(
                f"risk_budgets[{index}] must be finite and non-negative"
            )
        if numeric_budget in seen_budgets:
            raise ValueError(
                f"risk_budgets contains duplicate normalized budget {numeric_budget}"
            )
        numeric_budgets.append(numeric_budget)
        seen_budgets.add(numeric_budget)
    if isinstance(audit_points, bool) or not isinstance(audit_points, int):
        raise TypeError("audit_points must be an integer")
    if audit_points < 2:
        raise ValueError("audit_points must be at least 2")
    if not isinstance(tolerance, (int, float, np.floating)) or isinstance(tolerance, bool):
        raise TypeError("tolerance must be a real number")
    numeric_tolerance = float(tolerance)
    if not math.isfinite(numeric_tolerance) or numeric_tolerance <= 0.0:
        raise ValueError("tolerance must be finite and positive")
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int):
        raise TypeError("max_iterations must be an integer")
    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive")

    evaluation_opponent = opponent_policy or response_policy
    _validate_policy_game(
        resolved_game,
        evaluation_opponent,
        argument="opponent_policy",
    )
    baseline_worst_case = worst_case_value(
        resolved_game,
        equilibrium_policy,
        player_id,
    )

    candidate_cache: dict[float, openspiel_policy.TabularPolicy] = {}
    worst_case_cache: dict[float, float] = {0.0: baseline_worst_case}
    gap_cache: dict[float, float] = {0.0: 0.0}

    def candidate_at(weight: float) -> openspiel_policy.TabularPolicy:
        numeric_weight = float(weight)
        if numeric_weight not in candidate_cache:
            candidate_cache[numeric_weight] = mix_tabular_policies(
                equilibrium_policy,
                response_policy,
                numeric_weight,
                player_id=player_id,
            )
        return candidate_cache[numeric_weight]

    def gap_at(weight: float) -> float:
        numeric_weight = float(weight)
        if numeric_weight not in gap_cache:
            worst_case_cache[numeric_weight] = worst_case_value(
                resolved_game,
                candidate_at(numeric_weight),
                player_id,
            )
            gap_cache[numeric_weight] = max(
                0.0,
                baseline_worst_case - worst_case_cache[numeric_weight],
            )
        return gap_cache[numeric_weight]

    endpoint_gap = gap_at(1.0)
    audit_weights: np.ndarray | None = None
    audit_gaps: list[float] | None = None
    if any(
        endpoint_gap > budget + _NUMERIC_TOLERANCE for budget in numeric_budgets
    ):
        audit_weights = np.linspace(0.0, 1.0, audit_points, dtype=float)
        audit_gaps = [gap_at(float(weight)) for weight in audit_weights]

    safe_weights: dict[float, float] = {}
    for numeric_budget in numeric_budgets:
        if endpoint_gap <= numeric_budget + _NUMERIC_TOLERANCE:
            safe_weights[numeric_budget] = 1.0
            continue

        # At least this budget rejects weight one, so the shared audit was
        # materialized above.  Weight zero is always feasible by construction.
        assert audit_weights is not None
        assert audit_gaps is not None
        feasible = [
            gap <= numeric_budget + _NUMERIC_TOLERANCE for gap in audit_gaps
        ]
        safe_weight = max(
            float(weight)
            for weight, allowed in zip(audit_weights, feasible, strict=True)
            if allowed
        )

        # A feasible run not ending at one has a feasible-to-infeasible grid
        # transition.  Preserve that endpoint invariant while refining.  This
        # is valid without assuming anything about weights outside the bracket.
        for index in range(audit_points - 1):
            if not feasible[index] or feasible[index + 1]:
                continue
            low = float(audit_weights[index])
            high = float(audit_weights[index + 1])
            for _ in range(max_iterations):
                if high - low <= numeric_tolerance:
                    break
                midpoint = (low + high) / 2.0
                if gap_at(midpoint) <= numeric_budget + _NUMERIC_TOLERANCE:
                    low = midpoint
                else:
                    high = midpoint
            safe_weight = max(safe_weight, low)
        safe_weights[numeric_budget] = safe_weight

    results: dict[float, SafeResponseResult] = {}
    for numeric_budget in numeric_budgets:
        safe_weight = safe_weights[numeric_budget]
        safe_policy = candidate_at(safe_weight)
        safe_gap = gap_at(safe_weight)
        if safe_gap > numeric_budget + _NUMERIC_TOLERANCE:
            raise RuntimeError("audited safe response unexpectedly violates its risk budget")
        metrics = PolicyMetrics(
            expected_value=expected_value(
                resolved_game,
                safe_policy,
                player_id,
                evaluation_opponent,
            ),
            worst_case_value=worst_case_cache[safe_weight],
            security_gap=safe_gap,
        )
        results[numeric_budget] = SafeResponseResult(
            policy=safe_policy,
            weight=safe_weight,
            metrics=metrics,
        )
    return results


def max_safe_response_weight(
    game: GameLike,
    equilibrium_policy: openspiel_policy.TabularPolicy,
    response_policy: openspiel_policy.TabularPolicy,
    player_id: int,
    risk_budget: float,
    opponent_policy: openspiel_policy.Policy | None = None,
    *,
    audit_points: int = 17,
    tolerance: float = 1e-4,
    max_iterations: int = 64,
) -> SafeResponseResult:
    """Find one audited safe mixture via :func:`max_safe_response_weights`."""

    results = max_safe_response_weights(
        game,
        equilibrium_policy,
        response_policy,
        player_id,
        [risk_budget],
        opponent_policy,
        audit_points=audit_points,
        tolerance=tolerance,
        max_iterations=max_iterations,
    )
    return next(iter(results.values()))


def build_safe_response(
    game: GameLike,
    equilibrium_policy: openspiel_policy.TabularPolicy,
    response_policy: openspiel_policy.TabularPolicy,
    player_id: int,
    risk_budget: float,
    opponent_policy: openspiel_policy.Policy | None = None,
    *,
    audit_points: int = 17,
    tolerance: float = 1e-4,
    max_iterations: int = 64,
) -> SafeResponseResult:
    """Readable alias for :func:`max_safe_response_weight`."""

    return max_safe_response_weight(
        game,
        equilibrium_policy,
        response_policy,
        player_id,
        risk_budget,
        opponent_policy,
        audit_points=audit_points,
        tolerance=tolerance,
        max_iterations=max_iterations,
    )


# Short aliases used by experiment configuration/runner code.
archetype_policy = make_archetype_policy
tabular_best_response = best_response_policy


__all__ = [
    "ARCHETYPE_NAMES",
    "Archetype",
    "GameLike",
    "SafeResponseResult",
    "SemanticAction",
    "archetype_policy",
    "best_response_policy",
    "build_safe_response",
    "copy_tabular_policy",
    "expected_value",
    "make_archetype_policy",
    "max_safe_response_weight",
    "max_safe_response_weights",
    "mix_tabular_policies",
    "policy_metrics",
    "security_gap",
    "semantic_action",
    "solve_cfr_plus",
    "tabular_best_response",
    "worst_case_value",
]
