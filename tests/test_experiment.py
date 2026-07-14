from __future__ import annotations

import pytest

from strategic_bench.experiment import build_policy_manifest, run_benchmark


def _small_config() -> dict[str, object]:
    return {
        "games": {
            "kuhn_poker": {
                "cfr_iterations": 20,
                "observation_counts": [0, 3],
            }
        },
        "seeds": [7],
        "risk_budgets": [0.05],
        "opponents": ["aggressive", "passive", "loose", "tight"],
        "evaluation_opponents": {
            "aggro_loose": {"aggressive": 0.7, "loose": 0.3},
            "passive_tight": {"passive": 0.6, "tight": 0.4},
        },
        "observation_mode": "full-audit",
        "max_hands_per_observation": 4,
        "safe_search_audit_points": 9,
        "safe_search_tolerance": 0.01,
        "safe_search_max_iterations": 8,
    }


def test_small_benchmark_is_end_to_end_and_respects_every_budget() -> None:
    run = run_benchmark(_small_config())

    # 2 opponents × 2 seats × 1 seed × 2 observation budgets ×
    # (2 unconstrained rows + 3 rows for the single risk budget).
    assert len(run.rows) == 40
    assert run.metadata["row_count"] == 40
    assert run.metadata["claim_gate_passed"] is False
    assert set(run.metadata["evaluation_opponents"]) == {
        "aggro_loose",
        "passive_tight",
    }

    safe_rows = [row for row in run.rows if row.method.startswith("safe_")]
    assert safe_rows
    assert all(row.security_gap <= row.risk_budget + 1e-10 for row in safe_rows)
    assert {row.seat for row in run.rows} == {0, 1}
    assert {row.observations for row in run.rows} == {0, 3}
    assert run.metadata["safe_search"] == {
        "audit_points": 9,
        "tolerance": 0.01,
        "max_iterations": 8,
    }

    safe_oracle_rows = [row for row in run.rows if row.method == "safe_oracle_br"]
    assert safe_oracle_rows
    assert all(row.expected_value <= row.oracle_value + 1e-10 for row in safe_oracle_rows)
    assert all(row.oracle_gain_capture <= 1.0 + 1e-10 for row in safe_oracle_rows)


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("safe_search_audit_points", 1, "safe_search_audit_points"),
        ("safe_search_tolerance", 0.0, "safe_search_tolerance"),
        ("safe_search_max_iterations", 0, "safe_search_max_iterations"),
        ("max_hands_per_observation", 0, "max_hands_per_observation"),
    ],
)
def test_invalid_runtime_controls_are_rejected(
    key: str, value: object, message: str
) -> None:
    config = _small_config()
    config[key] = value

    with pytest.raises(ValueError, match=message):
        run_benchmark(config)


def test_unknown_evaluation_component_is_rejected() -> None:
    config = _small_config()
    config["evaluation_opponents"] = {"bad": {"unknown": 1.0}}

    with pytest.raises(ValueError, match="unknown components"):
        run_benchmark(config)


def test_policy_manifest_is_deterministic_and_covers_frozen_populations() -> None:
    first = build_policy_manifest(_small_config())
    second = build_policy_manifest(_small_config())

    assert first == second
    assert first["manifest_version"] == 2
    assert first["source_revision"] is None
    assert first["implementation_revision"] is None
    assert first["supported_seats"] == [0, 1]
    assert first["evaluation_population"] == {
        "seed": None,
        "dirichlet_alpha": None,
        "mixture_weights": {
            "aggro_loose": {"aggressive": 0.7, "loose": 0.3},
            "passive_tight": {"passive": 0.6, "tight": 0.4},
        },
    }
    game = first["games"]["kuhn_poker"]
    assert len(game["equilibrium_sha256"]) == 64
    assert set(game["catalog_sha256"]) == {
        "aggressive",
        "passive",
        "loose",
        "tight",
        "uniform",
    }
    assert set(game["evaluation_component_sha256"]) == {
        "aggressive",
        "passive",
        "loose",
        "tight",
    }
    assert set(game["evaluation_sha256"]) == {"aggro_loose", "passive_tight"}
    assert len(set(game["evaluation_sha256"].values())) == 2

    pinned = build_policy_manifest(_small_config(), source_revision="a" * 40)
    assert pinned["source_revision"] == "a" * 40
    assert pinned["implementation_revision"] == "a" * 40


def test_frozen_showdown_only_config_is_rejected_before_solving() -> None:
    config = _small_config()
    config["run_status"] = "frozen-test"
    config["observation_mode"] = "showdown-only"

    with pytest.raises(
        ValueError,
        match="showdown-only.*outcome-dependent filtering",
    ):
        run_benchmark(config)
