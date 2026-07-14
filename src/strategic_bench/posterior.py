"""Bayesian inference over a finite catalog of tabular opponent types."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from numbers import Real
from typing import TypeAlias

import numpy as np
import pyspiel
from open_spiel.python import policy

from strategic_bench.core import ActionObservation

PolicyCatalog: TypeAlias = Mapping[str, policy.Policy] | Sequence[policy.Policy]
Prior: TypeAlias = Mapping[str, float] | Sequence[float] | float | None


class FiniteTypePosterior:
    """A categorical posterior over candidate opponent policies.

    Candidate policies are tabularized once. Each observed action contributes
    its candidate-policy probability as a likelihood factor. Updates are
    accumulated in log space and the posterior-mean policy is a convex mixture
    of the candidate tables.
    """

    def __init__(
        self,
        game: pyspiel.Game,
        type_policies: PolicyCatalog,
        *,
        opponent_player: int | None = None,
        prior: Prior = None,
        likelihood_floor: float = 0.0,
    ) -> None:
        self.game = game
        self.opponent_player = _validate_player(game, opponent_player)
        self.type_names, candidates = _normalize_catalog(type_policies)
        self._type_policies = tuple(_to_tabular(candidate) for candidate in candidates)
        self._weights = _normalize_prior(prior, self.type_names)
        if not np.isfinite(likelihood_floor) or not 0.0 <= likelihood_floor < 1.0:
            raise ValueError("likelihood_floor must be finite and in [0, 1)")
        self.likelihood_floor = float(likelihood_floor)
        self.num_observations = 0

    @property
    def weights(self) -> np.ndarray:
        """Posterior probabilities in ``type_names`` order (returned as a copy)."""

        return self._weights.copy()

    @property
    def probabilities(self) -> dict[str, float]:
        """Posterior probabilities keyed by type name."""

        return dict(zip(self.type_names, self._weights.tolist(), strict=True))

    @property
    def type_policies(self) -> tuple[policy.TabularPolicy, ...]:
        """Tabularized candidate policies in ``type_names`` order."""

        return self._type_policies

    def update(self, observations: Iterable[ActionObservation]) -> FiniteTypePosterior:
        """Condition the posterior on opponent actions and return ``self``.

        The update is atomic: malformed or impossible evidence leaves the
        existing posterior unchanged.
        """

        evidence = tuple(observations)
        if not evidence:
            return self

        with np.errstate(divide="ignore"):
            log_weights = np.log(self._weights)

        for observation in evidence:
            likelihoods = np.asarray(
                [_action_likelihood(candidate, observation) for candidate in self._type_policies],
                dtype=np.float64,
            )
            if self.likelihood_floor > 0.0:
                likelihoods = np.maximum(likelihoods, self.likelihood_floor)
            with np.errstate(divide="ignore"):
                log_weights += np.log(likelihoods)

        finite = np.isfinite(log_weights)
        if not np.any(finite):
            raise ValueError("the observations have zero likelihood under every candidate type")
        normalizer = float(np.max(log_weights[finite]))
        unnormalized = np.exp(log_weights - normalizer)
        updated_weights = unnormalized / unnormalized.sum()

        self._weights = updated_weights
        self.num_observations += len(evidence)
        return self

    def mean_policy(self, opponent_player: int | None = None) -> policy.TabularPolicy:
        """Return the posterior-mean ``TabularPolicy``.

        If ``opponent_player`` is passed, only that player's information-state
        rows are materialized. Otherwise the player supplied at construction is
        retained; if neither is supplied, rows for all players are returned.
        """

        selected_player = (
            _validate_player(self.game, opponent_player)
            if opponent_player is not None
            else self.opponent_player
        )
        players = None if selected_player is None else [selected_player]
        result = policy.TabularPolicy(self.game, players=players)

        for key, row_index in result.state_lookup.items():
            mixture = np.zeros(self.game.num_distinct_actions(), dtype=np.float64)
            for weight, candidate in zip(self._weights, self._type_policies, strict=True):
                try:
                    candidate_row = candidate.policy_for_key(key)
                except KeyError as error:
                    raise ValueError(
                        f"candidate policy does not define information state {key!r}"
                    ) from error
                mixture += weight * np.asarray(candidate_row, dtype=np.float64)

            legal_mask = result.legal_actions_mask[row_index].astype(bool)
            mixture[~legal_mask] = 0.0
            row_total = float(mixture.sum())
            if not np.isfinite(row_total) or row_total <= 0.0:
                raise ValueError(f"posterior mixture is invalid at information state {key!r}")
            result.action_probability_array[row_index] = mixture / row_total

        return result

    # More explicit spelling for callers that prefer it.
    posterior_mean_policy = mean_policy


def infer_posterior(
    game: pyspiel.Game,
    type_policies: PolicyCatalog,
    observations: Iterable[ActionObservation],
    *,
    opponent_player: int | None = None,
    prior: Prior = None,
    likelihood_floor: float = 0.0,
) -> FiniteTypePosterior:
    """Construct and update a finite-type posterior in one call."""

    return FiniteTypePosterior(
        game,
        type_policies,
        opponent_player=opponent_player,
        prior=prior,
        likelihood_floor=likelihood_floor,
    ).update(observations)


def posterior_mean_policy(
    game: pyspiel.Game,
    type_policies: PolicyCatalog,
    observations: Iterable[ActionObservation],
    *,
    opponent_player: int | None = None,
    prior: Prior = None,
    likelihood_floor: float = 0.0,
) -> policy.TabularPolicy:
    """Infer a posterior and directly return its mean policy."""

    return infer_posterior(
        game,
        type_policies,
        observations,
        opponent_player=opponent_player,
        prior=prior,
        likelihood_floor=likelihood_floor,
    ).mean_policy()


def _normalize_catalog(
    type_policies: PolicyCatalog,
) -> tuple[tuple[str, ...], tuple[policy.Policy, ...]]:
    if isinstance(type_policies, Mapping):
        names = tuple(type_policies)
        candidates = tuple(type_policies.values())
    else:
        candidates = tuple(type_policies)
        names = tuple(f"type_{index}" for index in range(len(candidates)))
    if not candidates:
        raise ValueError("type_policies must contain at least one candidate")
    if len(set(names)) != len(names):
        raise ValueError("candidate type names must be unique")
    return names, candidates


def _to_tabular(candidate: policy.Policy) -> policy.TabularPolicy:
    if isinstance(candidate, policy.TabularPolicy):
        return candidate
    return candidate.to_tabular()


def _normalize_prior(prior: Prior, type_names: tuple[str, ...]) -> np.ndarray:
    count = len(type_names)
    if prior is None or isinstance(prior, Real):
        mass = 1.0 if prior is None else float(prior)
        values = np.full(count, mass, dtype=np.float64)
    elif isinstance(prior, Mapping):
        missing = set(type_names).difference(prior)
        extra = set(prior).difference(type_names)
        if missing or extra:
            raise ValueError(f"prior keys differ from type names; missing={missing}, extra={extra}")
        values = np.asarray([prior[name] for name in type_names], dtype=np.float64)
    else:
        values = np.asarray(tuple(prior), dtype=np.float64)
        if values.shape != (count,):
            raise ValueError(f"prior must contain {count} values, got shape {values.shape}")

    if not np.all(np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError("prior masses must be finite and non-negative")
    total = float(values.sum())
    if total <= 0.0:
        raise ValueError("prior must assign positive mass to at least one type")
    return values / total


def _validate_player(game: pyspiel.Game, player_id: int | None) -> int | None:
    if player_id is None:
        return None
    if isinstance(player_id, bool) or not isinstance(player_id, int):
        raise ValueError("opponent_player must be an integer or None")
    if not 0 <= player_id < game.num_players():
        raise ValueError(
            f"opponent_player must be in [0, {game.num_players() - 1}], got {player_id}"
        )
    return player_id


def _action_likelihood(candidate: policy.TabularPolicy, observation: ActionObservation) -> float:
    try:
        action_probabilities = candidate.policy_for_key(observation.information_state)
    except KeyError as error:
        raise ValueError(
            f"candidate policy does not define information state {observation.information_state!r}"
        ) from error
    if not 0 <= observation.action < len(action_probabilities):
        raise ValueError(f"observed action {observation.action} is outside the policy action space")
    likelihood = float(action_probabilities[observation.action])
    if not np.isfinite(likelihood) or not 0.0 <= likelihood <= 1.0 + 1e-12:
        raise ValueError(f"invalid action likelihood {likelihood}")
    return min(likelihood, 1.0)
