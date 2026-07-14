"""End-to-end experiment orchestration for the benchmark."""

from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import dataclass
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import numpy as np
import pyspiel
import yaml
from open_spiel.python import policy as openspiel_policy
from open_spiel.python.algorithms import exploitability

from strategic_bench.core import ExperimentRow, PolicyMetrics
from strategic_bench.observations import collect_action_observations
from strategic_bench.policies import (
    ARCHETYPE_NAMES,
    SafeResponseResult,
    best_response_policy,
    copy_tabular_policy,
    make_archetype_policy,
    max_safe_response_weights,
    mix_tabular_policies,
    policy_metrics,
    solve_cfr_plus,
)
from strategic_bench.posterior import FiniteTypePosterior


@dataclass(frozen=True, slots=True)
class BenchmarkRun:
    """Raw normalized rows plus audit metadata for one configured run."""

    rows: tuple[ExperimentRow, ...]
    metadata: dict[str, Any]


def build_policy_manifest(
    config: dict[str, Any], *, source_revision: str | None = None
) -> dict[str, Any]:
    """Materialize and hash every frozen policy without running observations."""

    _validate_config(config)
    opponents = tuple(config.get("opponents", ("aggressive", "passive", "loose", "tight")))
    invalid_opponents = sorted(set(opponents).difference(ARCHETYPE_NAMES))
    if invalid_opponents:
        raise ValueError(f"unknown opponents: {', '.join(invalid_opponents)}")
    evaluation_specs = _evaluation_opponent_specs(config, opponents)
    strength = float(config.get("catalog_strength", 1.2))
    catalog_weight = float(config.get("catalog_archetype_weight", 0.65))
    actual_weight = float(config.get("actual_archetype_weight", 0.85))

    games: dict[str, Any] = {}
    for game_name, raw_game_config in config["games"].items():
        game_config = _mapping(raw_game_config, f"games.{game_name}")
        game = pyspiel.load_game(str(game_name))
        iterations = _integer(game_config["cfr_iterations"], "cfr_iterations", minimum=0)
        equilibrium = solve_cfr_plus(game, iterations)
        catalog = {
            name: mix_tabular_policies(
                equilibrium,
                make_archetype_policy(game, name, strength=strength),
                catalog_weight,
            )
            for name in opponents
        }
        catalog["uniform"] = mix_tabular_policies(
            equilibrium,
            make_archetype_policy(game, "uniform", strength=strength),
            catalog_weight,
        )
        actual_components = {
            name: mix_tabular_policies(
                equilibrium,
                make_archetype_policy(game, name, strength=strength),
                actual_weight,
            )
            for name in opponents
        }
        evaluation = {
            name: _weighted_policy_mixture(actual_components, weights)
            for name, weights in evaluation_specs.items()
        }
        games[str(game_name)] = {
            "cfr_iterations": iterations,
            "equilibrium_sha256": _policy_sha256(equilibrium),
            "catalog_sha256": {
                name: _policy_sha256(candidate) for name, candidate in catalog.items()
            },
            "evaluation_component_sha256": {
                name: _policy_sha256(candidate)
                for name, candidate in actual_components.items()
            },
            "evaluation_sha256": {
                name: _policy_sha256(candidate) for name, candidate in evaluation.items()
            },
        }

    return {
        "manifest_version": 2,
        "source_revision": source_revision,
        "implementation_revision": source_revision,
        "config_sha256": config_sha256(config),
        "open_spiel": _package_version("open-spiel"),
        "supported_seats": [0, 1],
        "evaluation_population": {
            "seed": config.get("evaluation_population_seed"),
            "dirichlet_alpha": config.get(
                "evaluation_population_dirichlet_alpha"
            ),
            "mixture_weights": evaluation_specs,
        },
        "games": games,
    }


def config_sha256(config: dict[str, Any]) -> str:
    """Return the canonical hash used to bind configs, manifests, and runs."""

    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_config(path: str | Path) -> dict[str, Any]:
    """Load and minimally validate a YAML experiment configuration."""

    source = Path(path)
    payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("experiment config must be a YAML mapping")
    _validate_config(payload)
    return payload


def run_benchmark(config: dict[str, Any]) -> BenchmarkRun:
    """Execute all configured games and return raw per-unit rows."""

    _validate_config(config)
    seeds = _integer_list(config["seeds"], "seeds", minimum=0)
    global_budgets = _float_list(config["risk_budgets"], "risk_budgets", minimum=0.0)
    opponents = tuple(config.get("opponents", ("aggressive", "passive", "loose", "tight")))
    invalid_opponents = sorted(set(opponents).difference(ARCHETYPE_NAMES))
    if invalid_opponents:
        raise ValueError(f"unknown opponents: {', '.join(invalid_opponents)}")

    strength = float(config.get("catalog_strength", 1.2))
    catalog_weight = float(config.get("catalog_archetype_weight", 0.65))
    actual_weight = float(config.get("actual_archetype_weight", 0.85))
    prior = config.get("posterior_prior", 1.0)
    mode = str(config.get("observation_mode", "full-audit"))
    hand_factor = _integer(
        config.get("max_hands_per_observation", 10),
        "max_hands_per_observation",
        minimum=1,
    )
    search_audit_points = _integer(
        config.get("safe_search_audit_points", 17),
        "safe_search_audit_points",
        minimum=2,
    )
    search_tolerance = _positive_float(
        config.get("safe_search_tolerance", 1e-3),
        "safe_search_tolerance",
    )
    search_iterations = _integer(
        config.get("safe_search_max_iterations", 24),
        "safe_search_max_iterations",
        minimum=1,
    )
    evaluation_specs = _evaluation_opponent_specs(config, opponents)

    rows: list[ExperimentRow] = []
    game_metadata: dict[str, Any] = {}
    observation_audit: list[dict[str, Any]] = []

    for game_name, raw_game_config in config["games"].items():
        game_config = _mapping(raw_game_config, f"games.{game_name}")
        game = pyspiel.load_game(str(game_name))
        if game.num_players() != 2:
            raise ValueError(f"{game_name} is not a two-player game")
        iterations = _integer(game_config["cfr_iterations"], "cfr_iterations", minimum=0)
        observation_counts = _integer_list(
            game_config["observation_counts"],
            f"games.{game_name}.observation_counts",
            minimum=0,
        )
        budgets = _float_list(
            game_config.get("risk_budgets", global_budgets),
            f"games.{game_name}.risk_budgets",
            minimum=0.0,
        )

        print(f"[{game_name}] solving CFR+ for {iterations} iterations", flush=True)
        equilibrium = solve_cfr_plus(game, iterations)
        solver_exploitability = float(exploitability.exploitability(game, equilibrium))
        solver_nash_conv = float(exploitability.nash_conv(game, equilibrium))
        game_metadata[str(game_name)] = {
            "cfr_iterations": iterations,
            "cfr_exploitability": solver_exploitability,
            "cfr_nash_conv": solver_nash_conv,
            "observation_counts": observation_counts,
            "risk_budgets": budgets,
        }

        catalog = {
            name: mix_tabular_policies(
                equilibrium,
                make_archetype_policy(game, name, strength=strength),
                catalog_weight,
            )
            for name in opponents
        }
        catalog["uniform"] = mix_tabular_policies(
            equilibrium,
            make_archetype_policy(game, "uniform", strength=strength),
            catalog_weight,
        )

        actual_components = {
            name: mix_tabular_policies(
                equilibrium,
                make_archetype_policy(game, name, strength=strength),
                actual_weight,
            )
            for name in opponents
        }

        for opponent_name, component_weights in evaluation_specs.items():
            print(f"[{game_name}] opponent={opponent_name}", flush=True)
            actual_opponent = _weighted_policy_mixture(
                actual_components,
                component_weights,
            )
            for seat in range(2):
                opponent_seat = 1 - seat
                baseline = policy_metrics(
                    game,
                    equilibrium,
                    seat,
                    equilibrium,
                    actual_opponent,
                )
                oracle_response = best_response_policy(game, actual_opponent, seat)
                oracle_metrics = policy_metrics(
                    game,
                    oracle_response,
                    seat,
                    equilibrium,
                    actual_opponent,
                )
                safe_oracles = max_safe_response_weights(
                    game,
                    equilibrium,
                    oracle_response,
                    seat,
                    budgets,
                    actual_opponent,
                    audit_points=search_audit_points,
                    tolerance=search_tolerance,
                    max_iterations=search_iterations,
                )

                for seed in seeds:
                    max_observations = max(observation_counts)
                    num_hands = max(1, max_observations * hand_factor)
                    acting_policies = [equilibrium, equilibrium]
                    acting_policies[opponent_seat] = actual_opponent
                    observations = collect_action_observations(
                        game,
                        opponent_policy=actual_opponent,
                        opponent_player=opponent_seat,
                        num_hands=num_hands,
                        seed=seed,
                        mode=mode,
                        acting_policies=acting_policies,
                    )
                    if len(observations) < max_observations:
                        raise RuntimeError(
                            f"{game_name}/{opponent_name}/seat={seat}/seed={seed}: "
                            f"requested {max_observations} observations but {num_hands} hands "
                            f"produced only {len(observations)} in mode={mode}"
                        )
                    observation_audit.append(
                        {
                            "game": str(game_name),
                            "opponent": opponent_name,
                            "seat": seat,
                            "seed": seed,
                            "hands": num_hands,
                            "available_observations": len(observations),
                            "mode": mode,
                        }
                    )

                    for observation_count in observation_counts:
                        posterior = FiniteTypePosterior(
                            game,
                            catalog,
                            opponent_player=opponent_seat,
                            prior=prior,
                            likelihood_floor=1e-12,
                        ).update(observations[:observation_count])
                        estimated_opponent = posterior.mean_policy()
                        posterior_response = best_response_policy(game, estimated_opponent, seat)
                        posterior_metrics = policy_metrics(
                            game,
                            posterior_response,
                            seat,
                            equilibrium,
                            actual_opponent,
                        )

                        rows.extend(
                            _unconstrained_rows(
                                str(game_name),
                                opponent_name,
                                seat,
                                seed,
                                observation_count,
                                baseline,
                                posterior_metrics,
                                oracle_metrics,
                            )
                        )
                        safe_posteriors = max_safe_response_weights(
                            game,
                            equilibrium,
                            posterior_response,
                            seat,
                            budgets,
                            actual_opponent,
                            audit_points=search_audit_points,
                            tolerance=search_tolerance,
                            max_iterations=search_iterations,
                        )
                        for budget in budgets:
                            rows.extend(
                                _risk_budget_rows(
                                    str(game_name),
                                    opponent_name,
                                    seat,
                                    seed,
                                    observation_count,
                                    budget,
                                    baseline,
                                    safe_posteriors[budget],
                                    safe_oracles[budget],
                                    oracle_metrics,
                                )
                            )

    metadata = {
        "status": str(config.get("run_status", "development-pilot")),
        "claim_gate_passed": False,
        "config_sha256": config_sha256(config),
        "config": config,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "open_spiel": _package_version("open-spiel"),
            "strategic_agent_bench": _package_version("strategic-agent-bench"),
        },
        "games": game_metadata,
        "evaluation_opponents": evaluation_specs,
        "safe_search": {
            "audit_points": search_audit_points,
            "tolerance": search_tolerance,
            "max_iterations": search_iterations,
        },
        "observation_audit": observation_audit,
        "row_count": len(rows),
    }
    return BenchmarkRun(tuple(rows), metadata)


def _unconstrained_rows(
    game: str,
    opponent: str,
    seat: int,
    seed: int,
    observations: int,
    baseline: PolicyMetrics,
    posterior: PolicyMetrics,
    oracle: PolicyMetrics,
) -> list[ExperimentRow]:
    common = {
        "game": game,
        "opponent": opponent,
        "seat": seat,
        "seed": seed,
        "observations": observations,
        "risk_budget": -1.0,
        "baseline_value": baseline.expected_value,
        "oracle_value": oracle.expected_value,
    }
    return [
        ExperimentRow(
            **common,
            method="posterior_br",
            response_weight=1.0,
            expected_value=posterior.expected_value,
            worst_case_value=posterior.worst_case_value,
            security_gap=posterior.security_gap,
        ),
        ExperimentRow(
            **common,
            method="oracle_br",
            response_weight=1.0,
            expected_value=oracle.expected_value,
            worst_case_value=oracle.worst_case_value,
            security_gap=oracle.security_gap,
        ),
    ]


def _risk_budget_rows(
    game: str,
    opponent: str,
    seat: int,
    seed: int,
    observations: int,
    risk_budget: float,
    baseline: PolicyMetrics,
    safe_posterior: SafeResponseResult,
    safe_oracle: SafeResponseResult,
    oracle: PolicyMetrics,
) -> list[ExperimentRow]:
    common = {
        "game": game,
        "opponent": opponent,
        "seat": seat,
        "seed": seed,
        "observations": observations,
        "risk_budget": risk_budget,
        "baseline_value": baseline.expected_value,
        # The unrestricted best response is a true value upper bound against
        # the fixed evaluation opponent. Keeping this denominator consistent
        # across risk budgets makes oracle-gain capture directly comparable.
        "oracle_value": oracle.expected_value,
    }
    return [
        ExperimentRow(
            **common,
            method="equilibrium",
            response_weight=0.0,
            expected_value=baseline.expected_value,
            worst_case_value=baseline.worst_case_value,
            security_gap=baseline.security_gap,
        ),
        ExperimentRow(
            **common,
            method="safe_posterior_br",
            response_weight=safe_posterior.weight,
            expected_value=safe_posterior.metrics.expected_value,
            worst_case_value=safe_posterior.metrics.worst_case_value,
            security_gap=safe_posterior.metrics.security_gap,
        ),
        ExperimentRow(
            **common,
            method="safe_oracle_br",
            response_weight=safe_oracle.weight,
            expected_value=safe_oracle.metrics.expected_value,
            worst_case_value=safe_oracle.metrics.worst_case_value,
            security_gap=safe_oracle.metrics.security_gap,
        ),
    ]


def _validate_config(config: dict[str, Any]) -> None:
    for key in ("games", "seeds", "risk_budgets"):
        if key not in config:
            raise ValueError(f"experiment config is missing {key!r}")
    games = _mapping(config["games"], "games")
    if not games:
        raise ValueError("games must not be empty")
    for game_name, raw_game in games.items():
        game_config = _mapping(raw_game, f"games.{game_name}")
        for key in ("cfr_iterations", "observation_counts"):
            if key not in game_config:
                raise ValueError(f"games.{game_name} is missing {key!r}")
    _integer_list(config["seeds"], "seeds", minimum=0)
    _float_list(config["risk_budgets"], "risk_budgets", minimum=0.0)
    if _is_frozen_config(config):
        observation_mode = str(config.get("observation_mode", "full-audit"))
        if observation_mode == "showdown-only":
            raise ValueError(
                "frozen runs require observation_mode='full-audit'; "
                "observation_mode='showdown-only' uses outcome-dependent filtering, "
                "but the current action likelihood is not conditioned on that filtering"
            )


def _is_frozen_config(config: dict[str, Any]) -> bool:
    return str(config.get("run_status", "")).lower().startswith("frozen")


def _evaluation_opponent_specs(
    config: dict[str, Any], catalog_names: tuple[str, ...]
) -> dict[str, dict[str, float]]:
    raw_specs = config.get("evaluation_opponents")
    if raw_specs is None:
        return {name: {name: 1.0} for name in catalog_names}
    specs = _mapping(raw_specs, "evaluation_opponents")
    if not specs:
        raise ValueError("evaluation_opponents must not be empty")

    normalized: dict[str, dict[str, float]] = {}
    for evaluation_name, raw_components in specs.items():
        components = _mapping(raw_components, f"evaluation_opponents.{evaluation_name}")
        unknown = sorted(set(components).difference(catalog_names))
        if unknown:
            raise ValueError(
                f"evaluation_opponents.{evaluation_name} contains unknown components: "
                + ", ".join(unknown)
            )
        weights: dict[str, float] = {}
        for component, raw_weight in components.items():
            if isinstance(raw_weight, bool) or not isinstance(raw_weight, (int, float)):
                raise ValueError(
                    f"evaluation_opponents.{evaluation_name}.{component} must be numeric"
                )
            weight = float(raw_weight)
            if weight < 0.0:
                raise ValueError(
                    f"evaluation_opponents.{evaluation_name}.{component} must be non-negative"
                )
            if weight > 0.0:
                weights[str(component)] = weight
        total = sum(weights.values())
        if total <= 0.0:
            raise ValueError(f"evaluation_opponents.{evaluation_name} has zero total weight")
        normalized[str(evaluation_name)] = {
            component: weight / total for component, weight in weights.items()
        }
    return normalized


def _weighted_policy_mixture(
    policies: dict[str, Any], weights: dict[str, float]
) -> Any:
    """Build a key-aligned convex policy mixture from normalized weights."""

    items = [(policies[name], weight) for name, weight in weights.items() if weight > 0.0]
    if not items:
        raise ValueError("at least one positive policy weight is required")
    result = copy_tabular_policy(items[0][0])
    cumulative_weight = items[0][1]
    for next_policy, next_weight in items[1:]:
        combined_weight = cumulative_weight + next_weight
        result = mix_tabular_policies(
            result,
            next_policy,
            next_weight / combined_weight,
        )
        cumulative_weight = combined_weight
    return result


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping")
    return value


def _integer(value: Any, name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _integer_list(value: Any, name: str, *, minimum: int) -> list[int]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a non-empty list")
    result = [_integer(item, name, minimum=minimum) for item in value]
    if len(set(result)) != len(result):
        raise ValueError(f"{name} must not contain duplicates")
    return sorted(result)


def _float_list(value: Any, name: str, *, minimum: float) -> list[float]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a non-empty list")
    result: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"{name} values must be numeric")
        numeric = float(item)
        if numeric < minimum:
            raise ValueError(f"{name} values must be >= {minimum}")
        result.append(numeric)
    if len(set(result)) != len(result):
        raise ValueError(f"{name} must not contain duplicates")
    return sorted(result)


def _positive_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    numeric = float(value)
    if not np.isfinite(numeric) or numeric <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return numeric


def _package_version(distribution: str) -> str:
    try:
        return importlib_metadata.version(distribution)
    except importlib_metadata.PackageNotFoundError:
        return "editable/uninstalled"


def _policy_sha256(candidate: openspiel_policy.TabularPolicy) -> str:
    digest = hashlib.sha256()
    for key in sorted(candidate.state_lookup):
        digest.update(key.encode("utf-8"))
        digest.update(b"\0")
        row = np.asarray(candidate.policy_for_key(key), dtype="<f8")
        digest.update(row.tobytes(order="C"))
    return digest.hexdigest()


__all__ = [
    "BenchmarkRun",
    "build_policy_manifest",
    "config_sha256",
    "load_config",
    "run_benchmark",
]
