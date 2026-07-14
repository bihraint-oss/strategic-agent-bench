from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from typing import Any

import pandas as pd
import pytest

from strategic_bench.core import ExperimentRow
from strategic_bench.validation import validate_evaluation_integrity


def _config() -> dict[str, Any]:
    return {
        "games": {
            "kuhn_poker": {
                "cfr_iterations": 20,
                "observation_counts": [0, 3],
            },
            "leduc_poker": {
                "cfr_iterations": 10,
                "observation_counts": [1],
                "risk_budgets": [0.1],
            },
        },
        "seeds": [7],
        "risk_budgets": [0.05, 0.2],
        "opponents": ["aggressive", "passive", "loose", "tight"],
        "evaluation_opponents": {
            "mix_a": {"aggressive": 0.7, "loose": 0.3},
            "mix_b": {"passive": 0.4, "tight": 0.6},
        },
    }


def _config_hash(config: dict[str, Any]) -> str:
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _rows(config: dict[str, Any]) -> list[ExperimentRow]:
    rows: list[ExperimentRow] = []
    opponents = list(config["evaluation_opponents"])
    for game, game_config in config["games"].items():
        budgets = game_config.get("risk_budgets", config["risk_budgets"])
        for opponent in opponents:
            for seat in (0, 1):
                for seed in config["seeds"]:
                    for observations in game_config["observation_counts"]:
                        common = {
                            "game": game,
                            "opponent": opponent,
                            "seat": seat,
                            "seed": seed,
                            "observations": observations,
                            "response_weight": 1.0,
                            "expected_value": 0.1,
                            "worst_case_value": -0.2,
                            "security_gap": 0.3,
                            "baseline_value": 0.0,
                            "oracle_value": 0.2,
                        }
                        for method in ("posterior_br", "oracle_br"):
                            rows.append(
                                ExperimentRow(
                                    **common,
                                    method=method,
                                    risk_budget=-1.0,
                                )
                            )
                        for budget in budgets:
                            rows.append(
                                ExperimentRow(
                                    **(
                                        common
                                        | {
                                            "method": "equilibrium",
                                            "risk_budget": budget,
                                            "response_weight": 0.0,
                                            "security_gap": 0.0,
                                        }
                                    )
                                )
                            )
                            for method in ("safe_posterior_br", "safe_oracle_br"):
                                rows.append(
                                    ExperimentRow(
                                        **(
                                            common
                                            | {
                                                "method": method,
                                                "risk_budget": budget,
                                                "response_weight": 0.5,
                                                "security_gap": max(0.0, budget - 0.01),
                                            }
                                        )
                                    )
                                )
    return rows


def _fixture() -> tuple[list[ExperimentRow], dict[str, Any], dict[str, Any]]:
    config = _config()
    rows = _rows(config)
    config_sha256 = _config_hash(config)
    metadata = {
        "config": config,
        "config_sha256": config_sha256,
        "row_count": len(rows),
    }
    manifest = {"manifest_version": 1, "config_sha256": config_sha256}
    return rows, metadata, manifest


def test_complete_matrix_passes_and_result_is_strict_json_serializable() -> None:
    rows, metadata, manifest = _fixture()

    result = validate_evaluation_integrity(rows, metadata, manifest)

    # 64 Kuhn rows (two observation counts and two budgets) plus 20 Leduc rows
    # (one observation count and its game-level budget override).
    assert len(rows) == 84
    assert result["evaluation_integrity_passed"] is True
    assert result["scope"] == "local_evaluation_integrity"
    coverage = result["checks"]["expected_matrix_coverage"]
    assert coverage["passed"] is True
    assert coverage["expected_unique_row_count"] == 84
    assert coverage["actual_unique_valid_key_count"] == 84
    assert result["checks"]["safe_budget_compliance"]["safe_row_count"] == 40
    assert result["checks"]["manifest_config_hash"]["skipped"] is False
    json.dumps(result, allow_nan=False)


def test_dataframe_input_is_accepted_without_mutating_caller_data() -> None:
    rows, metadata, manifest = _fixture()
    frame = pd.DataFrame.from_records(row.to_dict() for row in rows)
    original = frame.copy(deep=True)

    result = validate_evaluation_integrity(frame, metadata, manifest)

    assert result["evaluation_integrity_passed"] is True
    pd.testing.assert_frame_equal(frame, original)


def test_missing_row_replaced_by_duplicate_fails_both_independent_checks() -> None:
    rows, metadata, manifest = _fixture()
    corrupted = [*rows[:-1], rows[0]]

    result = validate_evaluation_integrity(corrupted, metadata, manifest)

    assert result["checks"]["metadata_row_count"]["passed"] is True
    uniqueness = result["checks"]["unique_matrix_keys"]
    assert uniqueness["passed"] is False
    assert uniqueness["duplicate_key_count"] == 1
    assert uniqueness["duplicate_excess_row_count"] == 1
    coverage = result["checks"]["expected_matrix_coverage"]
    assert coverage["passed"] is False
    assert coverage["missing_count"] == 1
    assert coverage["unexpected_count"] == 0
    assert result["evaluation_integrity_passed"] is False


def test_unexpected_method_and_budget_are_reported_as_missing_and_unexpected() -> None:
    rows, metadata, manifest = _fixture()
    records = [row.to_dict() for row in rows]
    records[0]["method"] = "unregistered_method"
    records[1]["risk_budget"] = 0.05

    result = validate_evaluation_integrity(records, metadata, manifest)

    coverage = result["checks"]["expected_matrix_coverage"]
    assert coverage["passed"] is False
    assert coverage["missing_count"] == 2
    assert coverage["unexpected_count"] == 2
    assert {record["method"] for record in coverage["unexpected_keys"]} == {
        "oracle_br",
        "unregistered_method",
    }


def test_non_finite_metric_and_metadata_row_count_mismatch_fail_cleanly() -> None:
    rows, metadata, manifest = _fixture()
    records = [row.to_dict() for row in rows]
    records[0]["expected_value"] = float("nan")
    records[1]["oracle_gain_capture"] = float("inf")
    metadata = {**metadata, "row_count": len(records) + 1}

    result = validate_evaluation_integrity(records, metadata, manifest)

    finite = result["checks"]["finite_numeric_data"]
    assert finite["passed"] is False
    assert finite["non_finite_by_column"] == {
        "expected_value": 1,
        "oracle_gain_capture": 1,
    }
    assert result["checks"]["metadata_row_count"] == {
        "passed": False,
        "recorded_row_count": 85,
        "actual_row_count": 84,
    }
    json.dumps(result, allow_nan=False)


def test_safe_budget_tolerance_has_a_precise_boundary() -> None:
    rows, metadata, manifest = _fixture()
    records = [row.to_dict() for row in rows]
    index = next(
        index
        for index, row in enumerate(records)
        if row["method"] == "safe_posterior_br" and row["risk_budget"] == 0.05
    )
    records[index]["security_gap"] = 0.05 + 5e-11

    within = validate_evaluation_integrity(
        records, metadata, manifest, safety_tolerance=1e-10
    )
    assert within["checks"]["safe_budget_compliance"]["passed"] is True

    records[index]["security_gap"] = 0.05 + 2e-10
    outside = validate_evaluation_integrity(
        records, metadata, manifest, safety_tolerance=1e-10
    )
    safety = outside["checks"]["safe_budget_compliance"]
    assert safety["passed"] is False
    assert safety["violation_count"] == 1
    assert safety["violations"][0]["method"] == "safe_posterior_br"
    assert outside["evaluation_integrity_passed"] is False


def test_manifest_is_optional_but_a_supplied_mismatch_fails() -> None:
    rows, metadata, manifest = _fixture()

    without_manifest = validate_evaluation_integrity(rows, metadata)
    assert without_manifest["evaluation_integrity_passed"] is True
    assert without_manifest["checks"]["manifest_config_hash"] == {
        "passed": True,
        "skipped": True,
        "reason": "policy manifest was not supplied",
        "manifest_config_sha256": None,
    }

    bad_manifest = {**manifest, "config_sha256": "0" * 64}
    mismatch = validate_evaluation_integrity(rows, metadata, bad_manifest)
    assert mismatch["checks"]["metadata_config_hash"]["passed"] is True
    assert mismatch["checks"]["manifest_config_hash"]["passed"] is False
    assert mismatch["evaluation_integrity_passed"] is False


def test_embedded_config_hash_is_recomputed_instead_of_blindly_trusted() -> None:
    rows, metadata, manifest = _fixture()
    corrupted_metadata = deepcopy(metadata)
    corrupted_metadata["config"]["seeds"] = [8]

    result = validate_evaluation_integrity(rows, corrupted_metadata, manifest)

    assert result["checks"]["metadata_config_hash"]["passed"] is False
    assert result["checks"]["manifest_config_hash"]["passed"] is False
    coverage = result["checks"]["expected_matrix_coverage"]
    assert coverage["missing_count"] == 84
    assert coverage["unexpected_count"] == 84


def test_missing_required_column_returns_structured_failures() -> None:
    rows, metadata, manifest = _fixture()
    frame = pd.DataFrame.from_records(row.to_dict() for row in rows).drop(
        columns=["security_gap"]
    )

    result = validate_evaluation_integrity(frame, metadata, manifest)

    assert result["checks"]["required_columns"] == {
        "passed": False,
        "missing_columns": ["security_gap"],
    }
    assert result["checks"]["finite_numeric_data"]["passed"] is False
    assert result["checks"]["safe_budget_compliance"]["passed"] is False
    assert result["evaluation_integrity_passed"] is False


@pytest.mark.parametrize("tolerance", [-1.0, float("nan"), float("inf"), True])
def test_invalid_safety_tolerance_is_rejected(tolerance: object) -> None:
    rows, metadata, manifest = _fixture()

    with pytest.raises(ValueError, match="finite and non-negative"):
        validate_evaluation_integrity(
            rows,
            metadata,
            manifest,
            safety_tolerance=tolerance,  # type: ignore[arg-type]
        )
