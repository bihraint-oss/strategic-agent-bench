from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pandas as pd
import yaml

from strategic_bench import cli
from strategic_bench.experiment import BenchmarkRun, load_config


def _config() -> dict[str, object]:
    return {
        "games": {
            "kuhn_poker": {
                "cfr_iterations": 5,
                "observation_counts": [0],
            }
        },
        "seeds": [7],
        "risk_budgets": [0.05],
        "opponents": ["aggressive"],
        "evaluation_opponents": {"mixture": {"aggressive": 2.0}},
        "evaluation_population_seed": 123,
        "evaluation_population_dirichlet_alpha": 0.6,
        "observation_mode": "full-audit",
        "safe_search_audit_points": 3,
        "safe_search_tolerance": 0.01,
        "safe_search_max_iterations": 2,
        "run_status": "frozen-test",
    }


def _git(repo: Path, *arguments: str) -> str:
    completed = subprocess.run(
        ["git", *arguments],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _initialize_repo(tmp_path: Path) -> tuple[Path, Path, Path, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")
    config_path = repo / "frozen.yaml"
    config_path.write_text(yaml.safe_dump(_config(), sort_keys=False), encoding="utf-8")
    _git(repo, "add", "frozen.yaml")
    _git(repo, "commit", "-m", "freeze implementation and config")
    source_revision = _git(repo, "rev-parse", "HEAD")
    output = repo / "artifacts" / "frozen"
    assert (
        cli.main(
            [
                "manifest",
                "--config",
                str(config_path),
                "--output",
                str(output / "policy-manifest.json"),
            ]
        )
        == 0
    )
    _git(repo, "add", "artifacts/frozen/policy-manifest.json")
    _git(repo, "commit", "-m", "commit frozen policy manifest")
    return repo, config_path, output, source_revision


def test_manifest_cli_requires_a_clean_git_repository(
    tmp_path: Path,
    capsys,
) -> None:
    config_path = tmp_path / "frozen.yaml"
    config_path.write_text(yaml.safe_dump(_config()), encoding="utf-8")
    output = tmp_path / "policy-manifest.json"

    assert (
        cli.main(
            [
                "manifest",
                "--config",
                str(config_path),
                "--output",
                str(output),
            ]
        )
        == 2
    )
    assert "not inside a Git repository" in capsys.readouterr().err
    assert not output.exists()


def test_frozen_preflight_accepts_only_the_manifest_commit(tmp_path: Path) -> None:
    repo, config_path, output, source_revision = _initialize_repo(tmp_path)

    provenance = cli._preflight_frozen_run(
        config_path,
        output,
        load_config(config_path),
    )

    assert provenance.source_revision == source_revision
    assert provenance.run_head == _git(repo, "rev-parse", "HEAD")
    assert provenance.run_head != provenance.source_revision
    assert provenance.clean_before_run is True
    manifest = json.loads(provenance.manifest_path.read_text(encoding="utf-8"))
    assert manifest["evaluation_population"] == {
        "seed": 123,
        "dirichlet_alpha": 0.6,
        "mixture_weights": {"mixture": {"aggressive": 1.0}},
    }
    assert manifest["supported_seats"] == [0, 1]
    assert manifest["source_revision"] == source_revision
    assert manifest["implementation_revision"] == source_revision

    (repo / "README.md").write_text("post-freeze change\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "change source after manifest")

    try:
        cli._preflight_frozen_run(config_path, output, load_config(config_path))
    except cli.ProvenanceError as error:
        assert "unexpected committed paths: README.md" in str(error)
    else:
        raise AssertionError("post-source implementation change should fail preflight")


def test_frozen_preflight_recomputes_policy_hashes(tmp_path: Path) -> None:
    repo, config_path, output, _ = _initialize_repo(tmp_path)
    manifest_path = output / "policy-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["games"]["kuhn_poker"]["equilibrium_sha256"] = "0" * 64
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _git(repo, "add", "artifacts/frozen/policy-manifest.json")
    _git(repo, "commit", "-m", "tamper with policy hash")

    try:
        cli._preflight_frozen_run(config_path, output, load_config(config_path))
    except cli.ProvenanceError as error:
        assert "policy hashes or specifications do not reproduce" in str(error)
        assert "games" in str(error)
    else:
        raise AssertionError("tampered policy hash should fail preflight")


def test_frozen_run_records_preflight_revision_cleanliness_and_elapsed_time(
    tmp_path: Path,
    monkeypatch,
) -> None:
    repo, config_path, output, _ = _initialize_repo(tmp_path)
    expected_head = _git(repo, "rev-parse", "HEAD")
    fake_run = BenchmarkRun(rows=(), metadata={"games": {}})
    monkeypatch.setattr(cli, "run_benchmark", lambda config: fake_run)
    monkeypatch.setattr(cli, "rows_to_frame", lambda rows: pd.DataFrame())
    monkeypatch.setattr(cli, "write_summary", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        cli,
        "validate_evaluation_integrity",
        lambda *args, **kwargs: {"evaluation_integrity_passed": True},
    )

    assert cli._run(config_path, output) == 0

    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["run_head"] == expected_head
    assert metadata["clean_before_run"] is True
    assert metadata["benchmark_elapsed_seconds"] >= 0.0
