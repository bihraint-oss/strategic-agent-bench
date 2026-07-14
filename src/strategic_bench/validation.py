"""Evaluation-integrity checks for normalized benchmark results.

This module deliberately has a narrow scope: it verifies that a local result set is
complete and internally consistent with its recorded experiment configuration.  It
does not evaluate release, continuous-integration, or publication requirements.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, is_dataclass
from typing import Any, TypeAlias

import numpy as np
import pandas as pd

from strategic_bench.core import ExperimentRow

RowLike: TypeAlias = ExperimentRow | Mapping[str, Any]
RowsLike: TypeAlias = pd.DataFrame | Iterable[RowLike]

KEY_COLUMNS = (
    "game",
    "opponent",
    "seat",
    "seed",
    "observations",
    "method",
    "risk_budget",
)
NUMERIC_COLUMNS = (
    "seat",
    "seed",
    "observations",
    "risk_budget",
    "response_weight",
    "expected_value",
    "worst_case_value",
    "security_gap",
    "baseline_value",
    "oracle_value",
)
OPTIONAL_DERIVED_NUMERIC_COLUMNS = (
    "gain_over_equilibrium",
    "oracle_gain_capture",
)
REQUIRED_COLUMNS = (
    *KEY_COLUMNS,
    "response_weight",
    "expected_value",
    "worst_case_value",
    "security_gap",
    "baseline_value",
    "oracle_value",
)

UNCONSTRAINED_METHODS = ("posterior_br", "oracle_br")
SAFE_METHODS = ("safe_posterior_br", "safe_oracle_br")
BUDGETED_METHODS = ("equilibrium", *SAFE_METHODS)

_DEFAULT_OPPONENTS = ("aggressive", "passive", "loose", "tight")
_DETAIL_LIMIT = 25


def validate_evaluation_integrity(
    rows: RowsLike,
    metadata: Mapping[str, Any],
    policy_manifest: Mapping[str, Any] | None = None,
    *,
    safety_tolerance: float = 1e-10,
) -> dict[str, Any]:
    """Validate result completeness, safety, and recorded configuration hashes.

    The returned mapping contains only JSON-serializable values.  A missing policy
    manifest makes the manifest check explicitly skipped; all other checks still run.
    ``evaluation_integrity_passed`` is true exactly when every non-skipped check passes.
    """

    if not isinstance(metadata, Mapping):
        raise TypeError("metadata must be mapping-like")
    if policy_manifest is not None and not isinstance(policy_manifest, Mapping):
        raise TypeError("policy_manifest must be mapping-like when supplied")
    if (
        isinstance(safety_tolerance, bool)
        or not isinstance(safety_tolerance, (int, float))
        or not np.isfinite(float(safety_tolerance))
        or float(safety_tolerance) < 0.0
    ):
        raise ValueError("safety_tolerance must be finite and non-negative")

    frame = _rows_to_frame(rows)
    required_check = _required_columns_check(frame)
    normalized = _normalize_columns(frame)

    checks: dict[str, dict[str, Any]] = {
        "required_columns": required_check,
        "finite_numeric_data": _finite_numeric_check(normalized, required_check),
        "metadata_row_count": _metadata_row_count_check(normalized, metadata),
        "unique_matrix_keys": _duplicate_key_check(normalized, required_check),
        "expected_matrix_coverage": _matrix_coverage_check(
            normalized, metadata, required_check
        ),
        "safe_budget_compliance": _safe_budget_check(
            normalized,
            required_check,
            tolerance=float(safety_tolerance),
        ),
    }

    config_hash_check, computed_config_hash = _metadata_config_hash_check(metadata)
    checks["metadata_config_hash"] = config_hash_check
    checks["manifest_config_hash"] = _manifest_config_hash_check(
        metadata,
        policy_manifest,
        computed_config_hash=computed_config_hash,
    )

    passed = all(bool(check["passed"]) for check in checks.values())
    return {
        "evaluation_integrity_passed": passed,
        "scope": "local_evaluation_integrity",
        "checks": checks,
    }


def _rows_to_frame(rows: RowsLike) -> pd.DataFrame:
    if isinstance(rows, pd.DataFrame):
        return rows.copy(deep=True)

    records: list[dict[str, Any]] = []
    for row in rows:
        if isinstance(row, ExperimentRow):
            records.append(row.to_dict())
        elif isinstance(row, Mapping):
            records.append(dict(row))
        elif is_dataclass(row):
            records.append(asdict(row))
        else:
            raise TypeError(
                "rows must contain ExperimentRow objects or mapping-like records; "
                f"got {type(row).__name__}"
            )
    return pd.DataFrame.from_records(records)


def _required_columns_check(frame: pd.DataFrame) -> dict[str, Any]:
    missing = sorted(set(REQUIRED_COLUMNS).difference(frame.columns))
    return {
        "passed": not missing,
        "missing_columns": missing,
    }


def _normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    normalized = frame.copy(deep=True)
    for column in ("game", "opponent", "method"):
        if column in normalized:
            normalized[column] = normalized[column].astype("string")
    for column in (*NUMERIC_COLUMNS, *OPTIONAL_DERIVED_NUMERIC_COLUMNS):
        if column in normalized:
            normalized[column] = pd.to_numeric(normalized[column], errors="coerce")
    return normalized


def _finite_numeric_check(
    frame: pd.DataFrame, required_check: Mapping[str, Any]
) -> dict[str, Any]:
    missing_numeric = sorted(set(NUMERIC_COLUMNS).difference(frame.columns))
    non_finite: dict[str, int] = {}
    for column in (*NUMERIC_COLUMNS, *OPTIONAL_DERIVED_NUMERIC_COLUMNS):
        if column not in frame:
            continue
        values = frame[column].to_numpy(dtype=float)
        count = int((~np.isfinite(values)).sum())
        if count:
            non_finite[column] = count

    invalid_integral: dict[str, int] = {}
    for column in ("seat", "seed", "observations"):
        if column not in frame:
            continue
        values = frame[column].to_numpy(dtype=float)
        finite = np.isfinite(values)
        invalid = finite & (values != np.floor(values))
        if column in ("seed", "observations"):
            invalid |= finite & (values < 0.0)
        count = int(invalid.sum())
        if count:
            invalid_integral[column] = count

    missing_identifiers: dict[str, int] = {}
    for column in ("game", "opponent", "method"):
        if column not in frame:
            continue
        values = frame[column]
        count = int((values.isna() | (values.str.len() == 0)).sum())
        if count:
            missing_identifiers[column] = count

    passed = bool(required_check["passed"]) and not (
        missing_numeric or non_finite or invalid_integral or missing_identifiers
    )
    return {
        "passed": passed,
        "non_finite_by_column": non_finite,
        "invalid_integral_by_column": invalid_integral,
        "missing_identifier_by_column": missing_identifiers,
    }


def _metadata_row_count_check(
    frame: pd.DataFrame, metadata: Mapping[str, Any]
) -> dict[str, Any]:
    recorded = metadata.get("row_count")
    valid_recorded = (
        not isinstance(recorded, bool)
        and isinstance(recorded, (int, np.integer))
        and int(recorded) >= 0
    )
    actual = int(len(frame))
    return {
        "passed": bool(valid_recorded and int(recorded) == actual),
        "recorded_row_count": int(recorded) if valid_recorded else None,
        "actual_row_count": actual,
    }


def _duplicate_key_check(
    frame: pd.DataFrame, required_check: Mapping[str, Any]
) -> dict[str, Any]:
    if not bool(required_check["passed"]):
        return {
            "passed": False,
            "duplicate_key_count": 0,
            "duplicate_excess_row_count": 0,
            "duplicate_keys": [],
            "reason": "required matrix-key columns are missing",
        }

    duplicated = frame.duplicated(subset=list(KEY_COLUMNS), keep=False)
    duplicate_rows = frame.loc[duplicated, list(KEY_COLUMNS)]
    if duplicate_rows.empty:
        return {
            "passed": True,
            "duplicate_key_count": 0,
            "duplicate_excess_row_count": 0,
            "duplicate_keys": [],
        }

    counts = (
        duplicate_rows.value_counts(sort=False, dropna=False)
        .rename("row_count")
        .reset_index()
    )
    records = [_json_safe_record(record) for record in counts.to_dict(orient="records")]
    excess = int((counts["row_count"] - 1).sum())
    return {
        "passed": False,
        "duplicate_key_count": int(len(counts)),
        "duplicate_excess_row_count": excess,
        "duplicate_keys": records[:_DETAIL_LIMIT],
        "details_truncated": len(records) > _DETAIL_LIMIT,
    }


def _matrix_coverage_check(
    frame: pd.DataFrame,
    metadata: Mapping[str, Any],
    required_check: Mapping[str, Any],
) -> dict[str, Any]:
    if not bool(required_check["passed"]):
        return _failed_coverage("required matrix-key columns are missing")

    try:
        expected = _expected_matrix_keys(metadata)
    except (TypeError, ValueError) as exc:
        return _failed_coverage(str(exc))

    actual: set[tuple[str, str, int, int, int, str, float]] = set()
    invalid_key_rows = 0
    for raw in frame.loc[:, list(KEY_COLUMNS)].itertuples(index=False, name=None):
        key = _normalize_matrix_key(raw)
        if key is None:
            invalid_key_rows += 1
        else:
            actual.add(key)

    missing = sorted(expected.difference(actual))
    unexpected = sorted(actual.difference(expected))
    missing_records = [_key_record(key) for key in missing]
    unexpected_records = [_key_record(key) for key in unexpected]
    return {
        "passed": not missing and not unexpected and invalid_key_rows == 0,
        "expected_unique_row_count": len(expected),
        "actual_unique_valid_key_count": len(actual),
        "invalid_key_row_count": invalid_key_rows,
        "missing_count": len(missing),
        "unexpected_count": len(unexpected),
        "missing_keys": missing_records[:_DETAIL_LIMIT],
        "unexpected_keys": unexpected_records[:_DETAIL_LIMIT],
        "details_truncated": (
            len(missing_records) > _DETAIL_LIMIT or len(unexpected_records) > _DETAIL_LIMIT
        ),
    }


def _failed_coverage(reason: str) -> dict[str, Any]:
    return {
        "passed": False,
        "expected_unique_row_count": None,
        "actual_unique_valid_key_count": None,
        "invalid_key_row_count": None,
        "missing_count": None,
        "unexpected_count": None,
        "missing_keys": [],
        "unexpected_keys": [],
        "reason": reason,
    }


def _expected_matrix_keys(
    metadata: Mapping[str, Any],
) -> set[tuple[str, str, int, int, int, str, float]]:
    config = metadata.get("config")
    if not isinstance(config, Mapping):
        raise ValueError("metadata.config must be a mapping")

    raw_games = config.get("games")
    if not isinstance(raw_games, Mapping) or not raw_games:
        raise ValueError("metadata.config.games must be a non-empty mapping")

    seeds = _integer_sequence(config.get("seeds"), "metadata.config.seeds")
    global_budgets = _float_sequence(
        config.get("risk_budgets"), "metadata.config.risk_budgets", minimum=0.0
    )
    opponents = _evaluation_opponent_names(config)

    expected: set[tuple[str, str, int, int, int, str, float]] = set()
    for raw_game, raw_game_config in raw_games.items():
        game = str(raw_game)
        if not game:
            raise ValueError("metadata.config.games contains an empty game name")
        if not isinstance(raw_game_config, Mapping):
            raise ValueError(f"metadata.config.games.{game} must be a mapping")
        observations = _integer_sequence(
            raw_game_config.get("observation_counts"),
            f"metadata.config.games.{game}.observation_counts",
        )
        budgets = _float_sequence(
            raw_game_config.get("risk_budgets", global_budgets),
            f"metadata.config.games.{game}.risk_budgets",
            minimum=0.0,
        )

        for opponent in opponents:
            for seat in (0, 1):
                for seed in seeds:
                    for observation_count in observations:
                        for method in UNCONSTRAINED_METHODS:
                            expected.add(
                                (
                                    game,
                                    opponent,
                                    seat,
                                    seed,
                                    observation_count,
                                    method,
                                    -1.0,
                                )
                            )
                        for budget in budgets:
                            for method in BUDGETED_METHODS:
                                expected.add(
                                    (
                                        game,
                                        opponent,
                                        seat,
                                        seed,
                                        observation_count,
                                        method,
                                        budget,
                                    )
                                )
    return expected


def _evaluation_opponent_names(config: Mapping[str, Any]) -> list[str]:
    evaluation = config.get("evaluation_opponents")
    if evaluation is not None:
        if not isinstance(evaluation, Mapping) or not evaluation:
            raise ValueError("metadata.config.evaluation_opponents must be non-empty")
        names = [str(name) for name in evaluation]
    else:
        raw_opponents = config.get("opponents", _DEFAULT_OPPONENTS)
        if not isinstance(raw_opponents, (list, tuple)) or not raw_opponents:
            raise ValueError("metadata.config.opponents must be a non-empty sequence")
        names = [str(name) for name in raw_opponents]
    if any(not name for name in names) or len(set(names)) != len(names):
        raise ValueError("evaluation opponent names must be non-empty and unique")
    return names


def _integer_sequence(value: Any, name: str) -> list[int]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{name} must be a non-empty sequence")
    values: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, np.integer)):
            raise ValueError(f"{name} must contain non-negative integers")
        integer = int(item)
        if integer < 0:
            raise ValueError(f"{name} must contain non-negative integers")
        values.append(integer)
    if len(set(values)) != len(values):
        raise ValueError(f"{name} must not contain duplicates")
    return values


def _float_sequence(value: Any, name: str, *, minimum: float) -> list[float]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{name} must be a non-empty sequence")
    values: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float, np.number)):
            raise ValueError(f"{name} must contain finite numeric values")
        number = float(item)
        if not np.isfinite(number) or number < minimum:
            raise ValueError(f"{name} must contain finite values >= {minimum}")
        values.append(number)
    if len(set(values)) != len(values):
        raise ValueError(f"{name} must not contain duplicates")
    return values


def _normalize_matrix_key(
    raw: tuple[Any, ...],
) -> tuple[str, str, int, int, int, str, float] | None:
    game, opponent, seat, seed, observations, method, risk_budget = raw
    if pd.isna(game) or pd.isna(opponent) or pd.isna(method):
        return None
    numeric = np.asarray([seat, seed, observations, risk_budget], dtype=float)
    if not np.isfinite(numeric).all():
        return None
    if not all(float(value).is_integer() for value in numeric[:3]):
        return None
    return (
        str(game),
        str(opponent),
        int(seat),
        int(seed),
        int(observations),
        str(method),
        float(risk_budget),
    )


def _safe_budget_check(
    frame: pd.DataFrame,
    required_check: Mapping[str, Any],
    *,
    tolerance: float,
) -> dict[str, Any]:
    required = set(KEY_COLUMNS).union({"security_gap"})
    if not bool(required_check["passed"]) or not required.issubset(frame.columns):
        return {
            "passed": False,
            "safe_row_count": 0,
            "violation_count": 0,
            "max_excess": None,
            "tolerance": tolerance,
            "violations": [],
            "reason": "required safety columns are missing",
        }

    safe = frame.loc[frame["method"].isin(SAFE_METHODS), [*KEY_COLUMNS, "security_gap"]]
    if safe.empty:
        return {
            "passed": True,
            "safe_row_count": 0,
            "violation_count": 0,
            "max_excess": None,
            "tolerance": tolerance,
            "violations": [],
        }

    budgets = safe["risk_budget"].to_numpy(dtype=float)
    gaps = safe["security_gap"].to_numpy(dtype=float)
    finite = np.isfinite(budgets) & np.isfinite(gaps)
    excess = gaps - budgets
    violating = (~finite) | (budgets < 0.0) | (excess > tolerance)
    violation_frame = safe.loc[violating].copy()
    violation_frame["excess"] = excess[violating]
    records = [
        _json_safe_record(record)
        for record in violation_frame.to_dict(orient="records")[:_DETAIL_LIMIT]
    ]
    finite_excess = excess[np.isfinite(excess)]
    return {
        "passed": not bool(violating.any()),
        "safe_row_count": int(len(safe)),
        "violation_count": int(violating.sum()),
        "max_excess": float(finite_excess.max()) if len(finite_excess) else None,
        "tolerance": tolerance,
        "violations": records,
        "details_truncated": int(violating.sum()) > _DETAIL_LIMIT,
    }


def _metadata_config_hash_check(
    metadata: Mapping[str, Any],
) -> tuple[dict[str, Any], str | None]:
    recorded = metadata.get("config_sha256")
    config = metadata.get("config")
    if not isinstance(config, Mapping):
        return (
            {
                "passed": False,
                "recorded_config_sha256": str(recorded) if recorded is not None else None,
                "computed_config_sha256": None,
                "reason": "metadata.config must be a mapping",
            },
            None,
        )
    try:
        canonical = json.dumps(
            config,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        return (
            {
                "passed": False,
                "recorded_config_sha256": str(recorded) if recorded is not None else None,
                "computed_config_sha256": None,
                "reason": f"metadata.config is not canonically serializable: {exc}",
            },
            None,
        )
    computed = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    valid_recorded = isinstance(recorded, str) and len(recorded) == 64
    return (
        {
            "passed": bool(valid_recorded and recorded == computed),
            "recorded_config_sha256": recorded if valid_recorded else None,
            "computed_config_sha256": computed,
        },
        computed,
    )


def _manifest_config_hash_check(
    metadata: Mapping[str, Any],
    manifest: Mapping[str, Any] | None,
    *,
    computed_config_hash: str | None,
) -> dict[str, Any]:
    if manifest is None:
        return {
            "passed": True,
            "skipped": True,
            "reason": "policy manifest was not supplied",
            "manifest_config_sha256": None,
        }

    manifest_hash = manifest.get("config_sha256")
    recorded_hash = metadata.get("config_sha256")
    valid_manifest = isinstance(manifest_hash, str) and len(manifest_hash) == 64
    matches = bool(
        valid_manifest
        and isinstance(recorded_hash, str)
        and computed_config_hash is not None
        and manifest_hash == recorded_hash == computed_config_hash
    )
    return {
        "passed": matches,
        "skipped": False,
        "manifest_config_sha256": manifest_hash if valid_manifest else None,
        "metadata_config_sha256": recorded_hash if isinstance(recorded_hash, str) else None,
        "computed_config_sha256": computed_config_hash,
    }


def _key_record(
    key: tuple[str, str, int, int, int, str, float],
) -> dict[str, Any]:
    return dict(zip(KEY_COLUMNS, key, strict=True))


def _json_safe_record(record: Mapping[str, Any]) -> dict[str, Any]:
    return {str(key): _json_safe_scalar(value) for key, value in record.items()}


def _json_safe_scalar(value: Any) -> Any:
    if value is pd.NA or value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (str, int, float, bool)):
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value
    return str(value)


__all__ = [
    "BUDGETED_METHODS",
    "KEY_COLUMNS",
    "OPTIONAL_DERIVED_NUMERIC_COLUMNS",
    "REQUIRED_COLUMNS",
    "SAFE_METHODS",
    "UNCONSTRAINED_METHODS",
    "validate_evaluation_integrity",
]
