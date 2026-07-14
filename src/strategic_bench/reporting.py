"""Deterministic summaries and compact figures for benchmark results.

The benchmark observes each opponent repeatedly across seats and random seeds.  Those
rows are correlated, so uncertainty intervals resample whole opponents rather than
individual rows.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator

from strategic_bench.core import ExperimentRow

GROUP_COLUMNS = ("game", "method", "observations", "risk_budget")
CLUSTER_COLUMN = "opponent"
DEFAULT_METRICS = (
    "response_weight",
    "expected_value",
    "worst_case_value",
    "security_gap",
    "baseline_value",
    "oracle_value",
    "gain_over_equilibrium",
    "oracle_gain_capture",
)
DEFAULT_OBSERVATION_METHODS = (
    "equilibrium",
    "posterior_br",
    "safe_posterior_br",
)

_GAME_DISPLAY_NAMES = {
    "kuhn_poker": "Kuhn Poker",
    "leduc_poker": "Leduc Poker",
}

_SOURCE_METRICS = (
    "response_weight",
    "expected_value",
    "worst_case_value",
    "security_gap",
    "baseline_value",
    "oracle_value",
)
_RAW_COLUMNS = (*GROUP_COLUMNS, CLUSTER_COLUMN, *_SOURCE_METRICS)

RowLike: TypeAlias = ExperimentRow | Mapping[str, Any]
RowsLike: TypeAlias = pd.DataFrame | Iterable[RowLike]

_PAIR_COLUMNS = ("game", CLUSTER_COLUMN, "seat", "seed", "risk_budget")


def rows_to_frame(rows: RowsLike) -> pd.DataFrame:
    """Return a normalized frame from ``ExperimentRow`` objects or an input frame.

    Derived metrics are recomputed from their source columns so CSV input and typed
    rows use exactly the same definitions as :class:`~strategic_bench.core.ExperimentRow`.
    The returned frame is a copy and never mutates a caller-owned DataFrame.
    """

    if isinstance(rows, pd.DataFrame):
        frame = rows.copy(deep=True)
    else:
        records: list[dict[str, Any]] = []
        for row in rows:
            if isinstance(row, ExperimentRow):
                records.append(row.to_dict())
            elif isinstance(row, Mapping):
                records.append(dict(row))
            else:
                raise TypeError(
                    "rows must contain ExperimentRow objects or mapping-like records; "
                    f"got {type(row).__name__}"
                )
        frame = pd.DataFrame.from_records(records)

    if frame.empty and not set(_RAW_COLUMNS).issubset(frame.columns):
        return pd.DataFrame(columns=(*_RAW_COLUMNS, *DEFAULT_METRICS[-2:]))

    missing = sorted(set(_RAW_COLUMNS).difference(frame.columns))
    if missing:
        raise ValueError(f"result data is missing required columns: {', '.join(missing)}")

    for column in ("game", "method", CLUSTER_COLUMN):
        if frame[column].isna().any():
            raise ValueError(f"column {column!r} contains missing values")
        frame[column] = frame[column].astype(str)

    numeric_columns = ("observations", "risk_budget", *_SOURCE_METRICS)
    for column in numeric_columns:
        try:
            frame[column] = pd.to_numeric(frame[column], errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"column {column!r} must be numeric") from exc
        values = frame[column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"column {column!r} must contain only finite values")

    observations = frame["observations"].to_numpy(dtype=float)
    if (observations < 0).any() or not np.equal(observations, np.floor(observations)).all():
        raise ValueError("column 'observations' must contain non-negative integers")
    frame["observations"] = frame["observations"].astype(int)

    frame["gain_over_equilibrium"] = frame["expected_value"] - frame["baseline_value"]
    denominator = frame["oracle_value"] - frame["baseline_value"]
    frame["oracle_gain_capture"] = np.divide(
        frame["gain_over_equilibrium"],
        denominator,
        out=np.zeros(len(frame), dtype=float),
        where=np.abs(denominator.to_numpy(dtype=float)) >= 1e-12,
    )
    return frame


def summarize_results(
    rows: RowsLike,
    *,
    metrics: Sequence[str] = DEFAULT_METRICS,
    bootstrap_samples: int = 2_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> pd.DataFrame:
    """Aggregate results and compute opponent-clustered bootstrap intervals.

    The output has one row per ``game/method/observations/risk_budget`` combination.
    For each requested metric it contains ``*_mean``, ``*_ci_low`` and ``*_ci_high``.
    ``sample_count`` counts raw rows while ``opponent_count`` counts independent
    bootstrap clusters.
    """

    if bootstrap_samples <= 0:
        raise ValueError("bootstrap_samples must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    if not metrics:
        raise ValueError("at least one metric is required")

    frame = rows_to_frame(rows)
    metric_names = tuple(dict.fromkeys(metrics))
    missing_metrics = sorted(set(metric_names).difference(frame.columns))
    if missing_metrics:
        raise ValueError(f"unknown metrics: {', '.join(missing_metrics)}")

    output_columns = [
        *GROUP_COLUMNS,
        "sample_count",
        "opponent_count",
        "ci_confidence",
        "bootstrap_samples",
        "bootstrap_seed",
    ]
    for metric in metric_names:
        output_columns.extend((f"{metric}_mean", f"{metric}_ci_low", f"{metric}_ci_high"))
    if frame.empty:
        return pd.DataFrame(columns=output_columns)

    summaries: list[dict[str, Any]] = []
    grouped = frame.groupby(list(GROUP_COLUMNS), sort=True, dropna=False, observed=True)
    for raw_key, group in grouped:
        key = raw_key if isinstance(raw_key, tuple) else (raw_key,)
        record = dict(zip(GROUP_COLUMNS, key, strict=True))
        record.update(
            sample_count=int(len(group)),
            opponent_count=int(group[CLUSTER_COLUMN].nunique()),
            ci_confidence=float(confidence),
            bootstrap_samples=int(bootstrap_samples),
            bootstrap_seed=int(seed),
        )
        for metric in metric_names:
            values = group[metric].to_numpy(dtype=float)
            clusters = group[CLUSTER_COLUMN].to_numpy()
            metric_seed = _derived_seed(seed, (*key, metric))
            mean, low, high = _clustered_mean_interval(
                values,
                clusters,
                bootstrap_samples=bootstrap_samples,
                confidence=confidence,
                seed=metric_seed,
            )
            record[f"{metric}_mean"] = mean
            record[f"{metric}_ci_low"] = low
            record[f"{metric}_ci_high"] = high
        summaries.append(record)

    return (
        pd.DataFrame.from_records(summaries, columns=output_columns)
        .sort_values(list(GROUP_COLUMNS), kind="stable")
        .reset_index(drop=True)
    )


def paired_observation_improvement(
    rows: RowsLike,
    *,
    low_observations: int,
    high_observations: int,
    bootstrap_samples: int = 2_000,
    confidence: float = 0.95,
    seed: int = 0,
    relative_denominator_tolerance: float = 1e-12,
) -> pd.DataFrame:
    """Estimate the paired observation gain for ``safe_posterior_br``.

    Low- and high-observation rows are matched one-to-one on game, opponent, seat,
    seed, and risk budget.  The point estimate is the mean within-pair change in
    ``gain_over_equilibrium``.  Percentile intervals resample whole opponents and
    retain every matched seat/seed pair belonging to each sampled opponent, avoiding
    row-level pseudo-replication.

    One result row is returned per game and risk budget.  Relative improvement is
    reported only when the mean low-observation gain is safely different from zero;
    otherwise ``relative_improvement_percent`` is ``NaN``.
    """

    low = _validate_observation_count(low_observations, name="low_observations")
    high = _validate_observation_count(high_observations, name="high_observations")
    if low >= high:
        raise ValueError("low_observations must be smaller than high_observations")
    if bootstrap_samples <= 0:
        raise ValueError("bootstrap_samples must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    if (
        not np.isfinite(relative_denominator_tolerance)
        or relative_denominator_tolerance <= 0.0
    ):
        raise ValueError("relative_denominator_tolerance must be finite and positive")

    frame = rows_to_frame(rows)
    missing_pair_columns = sorted(set(_PAIR_COLUMNS).difference(frame.columns))
    if missing_pair_columns:
        raise ValueError(
            "paired observation analysis is missing required columns: "
            + ", ".join(missing_pair_columns)
        )
    for column in ("seat", "seed"):
        if frame[column].isna().any():
            raise ValueError(f"column {column!r} contains missing values")

    selected = frame.loc[
        frame["method"].eq("safe_posterior_br")
        & frame["observations"].isin((low, high))
    ].copy()
    if selected.empty:
        raise ValueError(
            "no safe_posterior_br rows found for requested observation counts "
            f"{low} and {high}"
        )

    uniqueness_columns = (*_PAIR_COLUMNS, "observations")
    duplicate_rows = selected.duplicated(list(uniqueness_columns), keep=False)
    if duplicate_rows.any():
        duplicate_count = int(duplicate_rows.sum())
        raise ValueError(
            "safe_posterior_br rows must be unique by "
            f"{', '.join(uniqueness_columns)}; found {duplicate_count} duplicate rows"
        )

    low_frame = selected.loc[selected["observations"].eq(low)]
    high_frame = selected.loc[selected["observations"].eq(high)]
    low_keys = pd.MultiIndex.from_frame(low_frame.loc[:, list(_PAIR_COLUMNS)])
    high_keys = pd.MultiIndex.from_frame(high_frame.loc[:, list(_PAIR_COLUMNS)])
    missing_at_high = low_keys.difference(high_keys)
    missing_at_low = high_keys.difference(low_keys)
    if len(missing_at_high) or len(missing_at_low):
        raise ValueError(
            "requested observation rows are not fully paired on "
            f"{', '.join(_PAIR_COLUMNS)}: {len(missing_at_high)} missing at "
            f"observations={high}; {len(missing_at_low)} missing at observations={low}"
        )

    low_values = low_frame.loc[:, [*_PAIR_COLUMNS, "gain_over_equilibrium"]].rename(
        columns={"gain_over_equilibrium": "low_gain"}
    )
    high_values = high_frame.loc[:, [*_PAIR_COLUMNS, "gain_over_equilibrium"]].rename(
        columns={"gain_over_equilibrium": "high_gain"}
    )
    paired = low_values.merge(
        high_values,
        on=list(_PAIR_COLUMNS),
        how="inner",
        sort=True,
        validate="one_to_one",
    )
    paired["gain_delta"] = paired["high_gain"] - paired["low_gain"]

    output_columns = [
        "game",
        "method",
        "low_observations",
        "high_observations",
        "risk_budget",
        "matched_pair_count",
        "opponent_count",
        "ci_confidence",
        "bootstrap_samples",
        "bootstrap_seed",
        "low_gain_mean",
        "high_gain_mean",
        "gain_delta_mean",
        "gain_delta_ci_low",
        "gain_delta_ci_high",
        "relative_improvement_percent",
    ]
    records: list[dict[str, Any]] = []
    grouped = paired.groupby(["game", "risk_budget"], sort=True, observed=True)
    for (game, risk_budget), group in grouped:
        deltas = group["gain_delta"].to_numpy(dtype=float)
        clusters = group[CLUSTER_COLUMN].to_numpy()
        group_seed = _derived_seed(
            seed,
            ("paired_observation_improvement", game, risk_budget, low, high),
        )
        delta_mean, ci_low, ci_high = _clustered_mean_interval(
            deltas,
            clusters,
            bootstrap_samples=bootstrap_samples,
            confidence=confidence,
            seed=group_seed,
        )
        low_mean = float(group["low_gain"].mean())
        high_mean = float(group["high_gain"].mean())
        relative_percent = np.nan
        if abs(low_mean) >= relative_denominator_tolerance:
            relative_percent = 100.0 * delta_mean / low_mean
        records.append(
            {
                "game": game,
                "method": "safe_posterior_br",
                "low_observations": low,
                "high_observations": high,
                "risk_budget": float(risk_budget),
                "matched_pair_count": int(len(group)),
                "opponent_count": int(group[CLUSTER_COLUMN].nunique()),
                "ci_confidence": float(confidence),
                "bootstrap_samples": int(bootstrap_samples),
                "bootstrap_seed": int(seed),
                "low_gain_mean": low_mean,
                "high_gain_mean": high_mean,
                "gain_delta_mean": delta_mean,
                "gain_delta_ci_low": ci_low,
                "gain_delta_ci_high": ci_high,
                "relative_improvement_percent": relative_percent,
            }
        )

    return pd.DataFrame.from_records(records, columns=output_columns)


def write_summary(
    rows_or_summary: RowsLike,
    output_dir: str | Path,
    *,
    metrics: Sequence[str] = DEFAULT_METRICS,
    bootstrap_samples: int = 2_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, Path]:
    """Write ``summary.csv``, ``summary.json`` and the two standard report figures.

    A previously summarized DataFrame is accepted as well as raw rows.  The returned
    dictionary makes the generated artifact paths convenient for CLI callers.
    """

    if _looks_like_summary(rows_or_summary):
        assert isinstance(rows_or_summary, pd.DataFrame)
        summary = rows_or_summary.copy(deep=True)
    else:
        summary = summarize_results(
            rows_or_summary,
            metrics=metrics,
            bootstrap_samples=bootstrap_samples,
            confidence=confidence,
            seed=seed,
        )

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    paths = {
        "summary_csv": destination / "summary.csv",
        "summary_json": destination / "summary.json",
        "risk_return_plot": destination / "risk_return.png",
        "observation_plot": destination / "observations.png",
    }

    ordered = summary.sort_values(list(GROUP_COLUMNS), kind="stable").reset_index(drop=True)
    ordered.to_csv(paths["summary_csv"], index=False, float_format="%.12g")
    records = [_json_record(record) for record in ordered.to_dict(orient="records")]
    paths["summary_json"].write_text(
        json.dumps(records, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    plot_risk_return(ordered, paths["risk_return_plot"])
    plot_observation_curves(ordered, paths["observation_plot"])
    return paths


def plot_risk_return(
    summary: pd.DataFrame,
    output_path: str | Path,
    *,
    observations: int | None = None,
) -> Path:
    """Plot realized security gap against gain over equilibrium.

    By default each method is shown at its largest available observation budget, which
    keeps the figure readable while retaining the risk-budget frontier.
    """

    _validate_plot_columns(
        summary,
        (
            *GROUP_COLUMNS,
            "security_gap_mean",
            "security_gap_ci_low",
            "security_gap_ci_high",
            "gain_over_equilibrium_mean",
            "gain_over_equilibrium_ci_low",
            "gain_over_equilibrium_ci_high",
        ),
    )
    frame = summary.copy(deep=True)
    if observations is None and not frame.empty:
        maximum = frame.groupby(["game", "method"], observed=True)["observations"].transform("max")
        frame = frame.loc[frame["observations"] == maximum]
    elif observations is not None:
        frame = frame.loc[frame["observations"] == observations]

    games = sorted(frame["game"].astype(str).unique()) if not frame.empty else []
    figure, axes = _figure_for_games(games)
    if not games:
        _draw_empty(axes[0])
    else:
        for axis, game in zip(axes, games, strict=True):
            game_frame = frame.loc[frame["game"].astype(str) == game]
            for method in sorted(game_frame["method"].astype(str).unique()):
                points = game_frame.loc[game_frame["method"].astype(str) == method].sort_values(
                    "risk_budget", kind="stable"
                )
                x = points["security_gap_mean"].to_numpy(dtype=float)
                y = points["gain_over_equilibrium_mean"].to_numpy(dtype=float)
                xerr = _asymmetric_errors(
                    x,
                    points["security_gap_ci_low"].to_numpy(dtype=float),
                    points["security_gap_ci_high"].to_numpy(dtype=float),
                )
                yerr = _asymmetric_errors(
                    y,
                    points["gain_over_equilibrium_ci_low"].to_numpy(dtype=float),
                    points["gain_over_equilibrium_ci_high"].to_numpy(dtype=float),
                )
                axis.errorbar(
                    x,
                    y,
                    xerr=xerr,
                    yerr=yerr,
                    marker="o",
                    markersize=4,
                    linewidth=1.4,
                    capsize=2,
                    label=method,
                )
            axis.axhline(0.0, color="0.75", linewidth=0.8)
            axis.axvline(0.0, color="0.75", linewidth=0.8)
            axis.set_title(_game_title(game))
            axis.set_xlabel("Mean security gap (risk)")
            axis.set_ylabel("Mean gain over equilibrium (return)")
            _set_decimal_ticks(axis, x=True, y=True)
            axis.grid(alpha=0.2, linewidth=0.6)
            axis.legend(fontsize=8, frameon=False)

    return _save_figure(figure, output_path)


def plot_observation_curves(
    summary: pd.DataFrame,
    output_path: str | Path,
    *,
    risk_budget: float | None = None,
    methods: Sequence[str] | None = DEFAULT_OBSERVATION_METHODS,
) -> Path:
    """Plot adaptation gain as the number of opponent observations increases.

    The default comparison focuses on the equilibrium, posterior best response, and
    safe posterior best response.  Passing ``methods=None`` restores an all-methods
    view.  Equilibrium is budget independent and therefore appears only once, while
    safe-method labels retain their risk budget.
    """

    _validate_plot_columns(
        summary,
        (
            *GROUP_COLUMNS,
            "gain_over_equilibrium_mean",
            "gain_over_equilibrium_ci_low",
            "gain_over_equilibrium_ci_high",
        ),
    )
    frame = summary.copy(deep=True)
    if methods is not None and not frame.empty:
        frame = frame.loc[frame["method"].astype(str).isin(tuple(methods))]
    if risk_budget is not None and not frame.empty:
        method_names = frame["method"].astype(str)
        budget_dependent = method_names.eq("equilibrium") | method_names.str.startswith("safe_")
        selected_budget = np.isclose(
            frame["risk_budget"].to_numpy(dtype=float), float(risk_budget)
        )
        frame = frame.loc[~budget_dependent.to_numpy() | selected_budget]

    if not frame.empty:
        equilibrium = frame.loc[frame["method"].astype(str) == "equilibrium"].sort_values(
            ["game", "observations", "risk_budget"], kind="stable"
        )
        equilibrium = equilibrium.drop_duplicates(
            subset=["game", "method", "observations"], keep="first"
        )
        frame = pd.concat(
            [frame.loc[frame["method"].astype(str) != "equilibrium"], equilibrium],
            ignore_index=True,
        )

    games = sorted(frame["game"].astype(str).unique()) if not frame.empty else []
    figure, axes = _figure_for_games(games)
    if not games:
        _draw_empty(axes[0])
    else:
        for axis, game in zip(axes, games, strict=True):
            game_frame = frame.loc[frame["game"].astype(str) == game]
            curve_groups = game_frame.groupby(["method", "risk_budget"], sort=True, observed=True)
            curve_count = len(curve_groups)
            for (method, budget), points in curve_groups:
                points = points.sort_values("observations", kind="stable")
                x = points["observations"].to_numpy(dtype=int)
                y = points["gain_over_equilibrium_mean"].to_numpy(dtype=float)
                yerr = _asymmetric_errors(
                    y,
                    points["gain_over_equilibrium_ci_low"].to_numpy(dtype=float),
                    points["gain_over_equilibrium_ci_high"].to_numpy(dtype=float),
                )
                label = str(method)
                if str(method).startswith("safe_"):
                    label = f"{method} · budget={float(budget):g}"
                axis.errorbar(
                    x,
                    y,
                    yerr=yerr,
                    marker="o",
                    markersize=4,
                    linewidth=1.4,
                    capsize=2,
                    label=label,
                )
            axis.axhline(0.0, color="0.75", linewidth=0.8)
            axis.set_title(_game_title(game))
            axis.set_xlabel("Opponent observations")
            axis.set_ylabel("Mean gain over equilibrium")
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))
            _set_decimal_ticks(axis, y=True)
            axis.grid(alpha=0.2, linewidth=0.6)
            axis.legend(fontsize=7, frameon=False, ncols=2 if curve_count > 3 else 1)

    return _save_figure(figure, output_path)


# Concise aliases for callers that prefer report-oriented names.
summarize = summarize_results
generate_report = write_summary


def _validate_observation_count(value: int, *, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a non-negative integer")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a non-negative integer") from exc
    if not np.isfinite(numeric) or numeric < 0.0 or not numeric.is_integer():
        raise ValueError(f"{name} must be a non-negative integer")
    return int(numeric)


def _clustered_mean_interval(
    values: np.ndarray,
    clusters: np.ndarray,
    *,
    bootstrap_samples: int,
    confidence: float,
    seed: int,
) -> tuple[float, float, float]:
    mean = float(np.mean(values))
    unique_clusters = np.unique(clusters)
    if len(unique_clusters) <= 1:
        return mean, mean, mean

    cluster_sums = np.asarray(
        [values[clusters == cluster].sum() for cluster in unique_clusters], dtype=float
    )
    cluster_counts = np.asarray(
        [np.count_nonzero(clusters == cluster) for cluster in unique_clusters], dtype=float
    )
    generator = np.random.default_rng(seed)
    sampled = generator.integers(
        0, len(unique_clusters), size=(bootstrap_samples, len(unique_clusters))
    )
    bootstrap_means = cluster_sums[sampled].sum(axis=1) / cluster_counts[sampled].sum(axis=1)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(bootstrap_means, (alpha, 1.0 - alpha))
    return mean, float(low), float(high)


def _derived_seed(seed: int, components: tuple[Any, ...]) -> int:
    payload = json.dumps((int(seed), *components), default=str, separators=(",", ":"))
    digest = hashlib.blake2b(payload.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


def _looks_like_summary(value: RowsLike) -> bool:
    return isinstance(value, pd.DataFrame) and {
        *GROUP_COLUMNS,
        "sample_count",
        "gain_over_equilibrium_mean",
        "security_gap_mean",
    }.issubset(value.columns)


def _json_record(record: Mapping[str, Any]) -> dict[str, Any]:
    converted: dict[str, Any] = {}
    for key, value in record.items():
        if isinstance(value, np.generic):
            value = value.item()
        if pd.isna(value):
            converted[key] = None
        elif isinstance(value, (str, int, float, bool)) or value is None:
            converted[key] = value
        else:
            converted[key] = str(value)
    return converted


def _validate_plot_columns(summary: pd.DataFrame, columns: Sequence[str]) -> None:
    if not isinstance(summary, pd.DataFrame):
        raise TypeError("summary must be a pandas DataFrame")
    missing = sorted(set(columns).difference(summary.columns))
    if missing:
        raise ValueError(f"summary is missing required columns: {', '.join(missing)}")


def _figure_for_games(games: Sequence[str]) -> tuple[Figure, list[Any]]:
    rows = max(1, len(games))
    figure = Figure(figsize=(7.2, 3.2 * rows), constrained_layout=True)
    FigureCanvasAgg(figure)
    axes_array = figure.subplots(rows, 1, squeeze=False)
    return figure, list(axes_array[:, 0])


def _draw_empty(axis: Any) -> None:
    axis.text(0.5, 0.5, "No results", ha="center", va="center", transform=axis.transAxes)
    axis.set_axis_off()


def _asymmetric_errors(center: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    return np.vstack((np.maximum(0.0, center - low), np.maximum(0.0, high - center)))


def _game_title(game: str) -> str:
    normalized = str(game).strip()
    return _GAME_DISPLAY_NAMES.get(
        normalized,
        normalized.replace("_", " ").replace("-", " ").title(),
    )


def _format_decimal_tick(value: float, _position: int | None = None) -> str:
    if np.isclose(value, 0.0, atol=1e-15):
        return "0"
    magnitude = abs(value)
    if magnitude < 1e-4 or magnitude >= 1e4:
        mantissa, exponent = f"{value:.3e}".split("e")
        mantissa = mantissa.rstrip("0").rstrip(".")
        return f"{mantissa}e{int(exponent)}"
    return f"{value:.6f}".rstrip("0").rstrip(".")


def _set_decimal_ticks(axis: Any, *, x: bool = False, y: bool = False) -> None:
    if x:
        axis.xaxis.set_major_formatter(FuncFormatter(_format_decimal_tick))
    if y:
        axis.yaxis.set_major_formatter(FuncFormatter(_format_decimal_tick))


def _save_figure(figure: Figure, output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160, bbox_inches="tight")
    return path
