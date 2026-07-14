from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import strategic_bench.reporting as reporting
from strategic_bench.core import ExperimentRow
from strategic_bench.reporting import (
    paired_observation_improvement,
    plot_observation_curves,
    plot_risk_return,
    rows_to_frame,
    summarize_results,
    write_summary,
)


def _row(
    opponent: str,
    expected_value: float,
    *,
    observations: int = 10,
    risk_budget: float = 0.05,
    seed: int = 1,
) -> ExperimentRow:
    return ExperimentRow(
        game="kuhn_poker",
        opponent=opponent,
        seat=seed % 2,
        seed=seed,
        observations=observations,
        method="safe_posterior_br",
        risk_budget=risk_budget,
        response_weight=0.5,
        expected_value=expected_value,
        worst_case_value=-0.06,
        security_gap=0.01,
        baseline_value=0.0,
        oracle_value=10.0,
    )


def _synthetic_rows() -> list[ExperimentRow]:
    # Unequal rows per opponent make it possible to detect accidental row-level bootstrap.
    return [
        _row("many", 0.0, seed=1),
        _row("many", 0.0, seed=2),
        _row("many", 0.0, seed=3),
        _row("many", 0.0, seed=4),
        _row("one", 10.0, seed=5),
        _row("many", 1.0, observations=25, seed=6),
        _row("one", 3.0, observations=25, seed=7),
    ]


def _paired_rows() -> list[ExperimentRow]:
    rows: list[ExperimentRow] = []
    for seed in range(4):
        rows.extend(
            (
                _row("many", 1.0, observations=0, seed=seed),
                _row("many", 2.0, observations=25, seed=seed),
            )
        )
    rows.extend(
        (
            _row("one", 0.0, observations=0, seed=10),
            _row("one", 10.0, observations=25, seed=10),
        )
    )
    return rows


def _plot_summary() -> pd.DataFrame:
    records: list[dict[str, float | int | str]] = []
    for observations in (0, 10):
        methods = (
            ("equilibrium", 0.05, 0.0, 0.0),
            ("equilibrium", 0.20, 0.0, 0.0),
            ("posterior_br", -1.0, 0.002 + observations * 0.0002, 0.006),
            (
                "safe_posterior_br",
                0.05,
                0.0015 + observations * 0.0002,
                0.001,
            ),
            (
                "safe_posterior_br",
                0.20,
                0.003 + observations * 0.0002,
                0.003,
            ),
            ("safe_oracle_br", 0.20, 0.008, 0.004),
        )
        for method, risk_budget, gain, security_gap in methods:
            records.append(
                {
                    "game": "kuhn_poker",
                    "method": method,
                    "observations": observations,
                    "risk_budget": risk_budget,
                    "gain_over_equilibrium_mean": gain,
                    "gain_over_equilibrium_ci_low": gain - 0.0002,
                    "gain_over_equilibrium_ci_high": gain + 0.0002,
                    "security_gap_mean": security_gap,
                    "security_gap_ci_low": security_gap - 0.0001,
                    "security_gap_ci_high": security_gap + 0.0001,
                }
            )
    return pd.DataFrame.from_records(records)


def _nonempty_tick_labels(axis, coordinate: str) -> list[str]:
    labels = axis.get_xticklabels() if coordinate == "x" else axis.get_yticklabels()
    return [label.get_text() for label in labels if label.get_text()]


def test_rows_to_frame_accepts_typed_rows_and_recomputes_derived_metrics() -> None:
    frame = rows_to_frame([_row("a", 2.5)])

    assert frame.loc[0, "gain_over_equilibrium"] == 2.5
    assert frame.loc[0, "oracle_gain_capture"] == 0.25
    assert frame.loc[0, "observations"] == 10

    input_frame = frame.copy()
    input_frame.loc[0, "gain_over_equilibrium"] = 999.0
    normalized = rows_to_frame(input_frame)
    assert normalized.loc[0, "gain_over_equilibrium"] == 2.5
    assert input_frame.loc[0, "gain_over_equilibrium"] == 999.0


def test_summary_is_clustered_deterministic_and_order_invariant() -> None:
    rows = _synthetic_rows()
    first = summarize_results(rows, bootstrap_samples=4_000, seed=47)
    shuffled = summarize_results(list(reversed(rows)), bootstrap_samples=4_000, seed=47)
    pd.testing.assert_frame_equal(first, shuffled)

    ten_observations = first.loc[first["observations"] == 10].iloc[0]
    assert ten_observations["sample_count"] == 5
    assert ten_observations["opponent_count"] == 2
    assert ten_observations["bootstrap_seed"] == 47
    assert ten_observations["expected_value_mean"] == 2.0
    # Whole-opponent resampling can select the singleton opponent twice; a row bootstrap
    # over the five observations cannot produce this upper endpoint.
    assert ten_observations["expected_value_ci_low"] == 0.0
    assert ten_observations["expected_value_ci_high"] == 10.0


def test_paired_observation_improvement_is_clustered_paired_and_deterministic() -> None:
    rows = _paired_rows()
    first = paired_observation_improvement(
        rows,
        low_observations=0,
        high_observations=25,
        bootstrap_samples=4_000,
        seed=47,
    )
    reversed_result = paired_observation_improvement(
        list(reversed(rows)),
        low_observations=0,
        high_observations=25,
        bootstrap_samples=4_000,
        seed=47,
    )
    pd.testing.assert_frame_equal(first, reversed_result)

    result = first.iloc[0]
    assert result["method"] == "safe_posterior_br"
    assert result["matched_pair_count"] == 5
    assert result["opponent_count"] == 2
    assert result["low_gain_mean"] == pytest.approx(0.8)
    assert result["high_gain_mean"] == pytest.approx(3.6)
    assert result["gain_delta_mean"] == pytest.approx(2.8)
    assert result["relative_improvement_percent"] == pytest.approx(350.0)
    # Whole-opponent resampling can select the singleton opponent twice. A row-level
    # bootstrap over five paired deltas cannot produce this percentile endpoint.
    assert result["gain_delta_ci_low"] == pytest.approx(1.0)
    assert result["gain_delta_ci_high"] == pytest.approx(10.0)


def test_paired_observation_improvement_omits_unsafe_relative_percentage() -> None:
    rows = [
        _row("only", 1e-14, observations=0, seed=1),
        _row("only", 1.0, observations=25, seed=1),
    ]

    result = paired_observation_improvement(
        rows,
        low_observations=0,
        high_observations=25,
        bootstrap_samples=50,
    ).iloc[0]

    assert np.isnan(result["relative_improvement_percent"])
    assert result["gain_delta_ci_low"] == result["gain_delta_mean"]
    assert result["gain_delta_ci_high"] == result["gain_delta_mean"]


def test_paired_observation_improvement_rejects_unmatched_or_duplicate_rows() -> None:
    rows = _paired_rows()
    with pytest.raises(ValueError, match=r"1 missing at observations=25"):
        paired_observation_improvement(
            rows[:-1],
            low_observations=0,
            high_observations=25,
            bootstrap_samples=50,
        )

    with pytest.raises(ValueError, match="found 2 duplicate rows"):
        paired_observation_improvement(
            [*rows, rows[0]],
            low_observations=0,
            high_observations=25,
            bootstrap_samples=50,
        )


def test_dataframe_input_and_single_opponent_interval() -> None:
    frame = rows_to_frame([_row("only", 1.25), _row("only", 2.75, seed=2)])
    summary = summarize_results(frame, bootstrap_samples=100, seed=9)

    row = summary.iloc[0]
    assert row["expected_value_mean"] == 2.0
    assert row["expected_value_ci_low"] == 2.0
    assert row["expected_value_ci_high"] == 2.0


def test_write_summary_and_plot_functions_create_deterministic_artifacts(tmp_path) -> None:
    paths = write_summary(_synthetic_rows(), tmp_path / "report", bootstrap_samples=500, seed=17)

    assert set(paths) == {
        "summary_csv",
        "summary_json",
        "risk_return_plot",
        "observation_plot",
    }
    assert all(path.is_file() and path.stat().st_size > 0 for path in paths.values())
    assert paths["risk_return_plot"].read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert paths["observation_plot"].read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    csv_records = pd.read_csv(paths["summary_csv"])
    json_records = json.loads(paths["summary_json"].read_text(encoding="utf-8"))
    assert len(csv_records) == len(json_records) == 2
    assert json_records[0]["sample_count"] == 5

    # Plotters also accept an already summarized DataFrame directly.
    risk_path = plot_risk_return(csv_records, tmp_path / "risk.png")
    observations_path = plot_observation_curves(csv_records, tmp_path / "observations.png")
    assert risk_path.is_file()
    assert observations_path.is_file()


def test_observation_plot_focuses_methods_deduplicates_equilibrium_and_formats_axes(
    tmp_path, monkeypatch
) -> None:
    captured = {}
    original_save = reporting._save_figure

    def capture_figure(figure, output_path):
        path = original_save(figure, output_path)
        figure.canvas.draw()
        captured["figure"] = figure
        return path

    monkeypatch.setattr(reporting, "_save_figure", capture_figure)
    path = plot_observation_curves(_plot_summary(), tmp_path / "observations-focused.png")

    assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    axis = captured["figure"].axes[0]
    assert axis.get_title() == "Kuhn Poker"
    assert axis.get_legend_handles_labels()[1] == [
        "equilibrium",
        "posterior_br",
        "safe_posterior_br · budget=0.05",
        "safe_posterior_br · budget=0.2",
    ]
    equilibrium_curves = [
        container for container in axis.containers if container.get_label() == "equilibrium"
    ]
    assert len(equilibrium_curves) == 1
    assert list(equilibrium_curves[0].lines[0].get_xdata()) == [0, 10]

    labels = _nonempty_tick_labels(axis, "y")
    assert len(labels) == len(set(labels))
    assert any("." in label or "e" in label for label in labels if label != "0")


def test_risk_return_plot_uses_friendly_title_and_decimal_ticks(tmp_path, monkeypatch) -> None:
    captured = {}
    original_save = reporting._save_figure

    def capture_figure(figure, output_path):
        path = original_save(figure, output_path)
        figure.canvas.draw()
        captured["figure"] = figure
        return path

    monkeypatch.setattr(reporting, "_save_figure", capture_figure)
    path = plot_risk_return(_plot_summary(), tmp_path / "risk-return-decimals.png")

    assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    axis = captured["figure"].axes[0]
    assert axis.get_title() == "Kuhn Poker"
    for coordinate in ("x", "y"):
        labels = _nonempty_tick_labels(axis, coordinate)
        assert len(labels) == len(set(labels))
        assert any("." in label or "e" in label for label in labels if label != "0")


def test_zero_oracle_denominator_matches_experiment_row_semantics() -> None:
    row = _row("a", 1.0)
    frame = pd.DataFrame([row.to_dict()])
    frame["baseline_value"] = 2.0
    frame["oracle_value"] = 2.0

    normalized = rows_to_frame(frame)
    assert normalized.loc[0, "gain_over_equilibrium"] == -1.0
    assert normalized.loc[0, "oracle_gain_capture"] == 0.0
    assert np.isfinite(normalized.loc[0, "oracle_gain_capture"])
