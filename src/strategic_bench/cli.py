"""Command-line interface for running and reproducing benchmark artifacts."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import pyspiel

from strategic_bench.experiment import (
    build_policy_manifest,
    config_sha256,
    load_config,
    run_benchmark,
)
from strategic_bench.observations import collect_action_observations
from strategic_bench.policies import (
    best_response_policy,
    make_archetype_policy,
    max_safe_response_weight,
    mix_tabular_policies,
    policy_metrics,
    solve_cfr_plus,
)
from strategic_bench.posterior import FiniteTypePosterior
from strategic_bench.reporting import (
    paired_observation_improvement,
    rows_to_frame,
    write_summary,
)
from strategic_bench.validation import validate_evaluation_integrity


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="strategic-bench")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("smoke", help="run a deterministic Kuhn end-to-end check")

    run_parser = subparsers.add_parser("run", help="run a configured benchmark")
    run_parser.add_argument("--config", type=Path, required=True)
    run_parser.add_argument("--output", type=Path, required=True)

    manifest_parser = subparsers.add_parser(
        "manifest", help="materialize and hash the frozen policy population"
    )
    manifest_parser.add_argument("--config", type=Path, required=True)
    manifest_parser.add_argument("--output", type=Path, required=True)

    summary_parser = subparsers.add_parser("summarize", help="summarize raw results")
    summary_parser.add_argument("--input", type=Path, required=True)
    summary_parser.add_argument("--output", type=Path)
    summary_parser.add_argument("--bootstrap-samples", type=int, default=2_000)
    summary_parser.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "smoke":
            return _smoke()
        if args.command == "run":
            return _run(args.config, args.output)
        if args.command == "manifest":
            return _write_manifest(args.config, args.output)
        if args.command == "summarize":
            output = args.output or args.input.parent
            frame = pd.read_csv(args.input)
            paths = write_summary(
                frame,
                output,
                bootstrap_samples=args.bootstrap_samples,
                seed=args.seed,
            )
            print(json.dumps({key: str(path) for key, path in paths.items()}, indent=2))
            return 0
    except ProvenanceError as error:
        print(f"provenance gate failed: {error}", file=sys.stderr)
        return 2
    raise AssertionError(f"unhandled command {args.command!r}")


def _run(config_path: Path, output: Path) -> int:
    config = load_config(config_path)
    frozen = _is_frozen(config)
    provenance = (
        _preflight_frozen_run(config_path, output, config) if frozen else None
    )
    started = time.perf_counter()
    run = run_benchmark(config)
    elapsed_seconds = time.perf_counter() - started
    run.metadata.update(
        {
            "run_head": provenance.run_head if provenance else _git_head(config_path.parent),
            "clean_before_run": provenance.clean_before_run if provenance else None,
            "benchmark_elapsed_seconds": elapsed_seconds,
        }
    )
    output.mkdir(parents=True, exist_ok=True)
    frame = rows_to_frame(run.rows)
    results_path = output / "results.csv"
    jsonl_path = output / "results.jsonl"
    metadata_path = output / "metadata.json"
    frame.to_csv(results_path, index=False, float_format="%.12g")
    jsonl_path.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in frame.to_dict("records")),
        encoding="utf-8",
    )
    metadata_path.write_text(
        json.dumps(run.metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    report_paths = write_summary(run.rows, output, seed=int(config.get("bootstrap_seed", 0)))
    improvement_frames = []
    for game_name, game_metadata in run.metadata["games"].items():
        counts = list(game_metadata["observation_counts"])
        if len(counts) < 2:
            continue
        improvement_frames.append(
            paired_observation_improvement(
                frame.loc[frame["game"].eq(game_name)],
                low_observations=min(counts),
                high_observations=max(counts),
                seed=int(config.get("bootstrap_seed", 0)),
            )
        )
    improvement_paths: dict[str, str] = {}
    if improvement_frames:
        improvement = pd.concat(improvement_frames, ignore_index=True)
        improvement_csv = output / "observation-improvement.csv"
        improvement_json = output / "observation-improvement.json"
        improvement.to_csv(improvement_csv, index=False, float_format="%.12g")
        improvement_json.write_text(
            json.dumps(improvement.to_dict("records"), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        improvement_paths = {
            "observation_improvement_csv": str(improvement_csv),
            "observation_improvement_json": str(improvement_json),
        }
    manifest_path = output / "policy-manifest.json"
    policy_manifest = None
    if manifest_path.is_file():
        policy_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    integrity = validate_evaluation_integrity(
        frame,
        run.metadata,
        policy_manifest,
    )
    integrity_path = output / "integrity-validation.json"
    integrity_path.write_text(
        json.dumps(integrity, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    payload = {
        "rows": len(frame),
        "results_csv": str(results_path),
        "results_jsonl": str(jsonl_path),
        "metadata": str(metadata_path),
        "integrity_validation": str(integrity_path),
        **improvement_paths,
        **{key: str(path) for key, path in report_paths.items()},
    }
    print(json.dumps(payload, indent=2))
    return 0 if integrity["evaluation_integrity_passed"] else 2


class ProvenanceError(RuntimeError):
    """A frozen artifact cannot be tied to a reproducible committed source tree."""


@dataclass(frozen=True, slots=True)
class FrozenRunProvenance:
    repo_root: Path
    manifest_path: Path
    run_head: str
    source_revision: str
    clean_before_run: bool


def _write_manifest(config_path: Path, output_path: Path) -> int:
    """Write a manifest bound to a clean implementation commit."""

    config_path = config_path.resolve()
    config = load_config(config_path)
    repo_root = _require_git_repository(config_path.parent)
    _require_clean_worktree(repo_root, action="generate a policy manifest")
    revision = _git_output(repo_root, "rev-parse", "HEAD")
    manifest = build_policy_manifest(config, source_revision=revision)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(str(output_path))
    return 0


def _preflight_frozen_run(
    config_path: Path,
    output: Path,
    config: dict[str, Any],
) -> FrozenRunProvenance:
    """Verify a committed manifest before any claim-bearing benchmark work."""

    config_path = config_path.resolve()
    repo_root = _require_git_repository(config_path.parent)
    _require_clean_worktree(repo_root, action="start a frozen benchmark")
    run_head = _git_output(repo_root, "rev-parse", "HEAD")

    manifest_path = (output.resolve() / "policy-manifest.json").resolve()
    try:
        manifest_relative = manifest_path.relative_to(repo_root).as_posix()
    except ValueError as error:
        raise ProvenanceError(
            "the frozen output directory must be inside the config's Git repository "
            "so output/policy-manifest.json can be committed"
        ) from error

    tracked = _git(
        repo_root,
        "ls-files",
        "--error-unmatch",
        "--",
        manifest_relative,
    )
    committed = _git(repo_root, "cat-file", "-e", f"HEAD:{manifest_relative}")
    if tracked.returncode != 0 or committed.returncode != 0:
        raise ProvenanceError(
            f"{manifest_relative} must be tracked and committed before a frozen run; "
            "generate it with `strategic-bench manifest`, then commit only that file"
        )

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ProvenanceError(
            f"cannot read a valid JSON policy manifest at {manifest_relative}: {error}"
        ) from error
    if not isinstance(manifest, dict):
        raise ProvenanceError(f"{manifest_relative} must contain a JSON object")

    expected_config_hash = config_sha256(config)
    if manifest.get("config_sha256") != expected_config_hash:
        raise ProvenanceError(
            "policy manifest config hash does not match the selected config; "
            "return to a clean implementation commit, regenerate the manifest, and commit it"
        )

    source_revision = manifest.get("source_revision")
    if not isinstance(source_revision, str) or not source_revision:
        raise ProvenanceError(
            "policy manifest is missing source_revision; regenerate it from a clean Git commit"
        )
    if manifest.get("implementation_revision") != source_revision:
        raise ProvenanceError(
            "policy manifest implementation_revision must equal source_revision"
        )
    resolved_source = _git(repo_root, "rev-parse", f"{source_revision}^{{commit}}")
    if resolved_source.returncode != 0:
        raise ProvenanceError(
            f"policy manifest source_revision {source_revision!r} is not a local commit"
        )
    if resolved_source.stdout.strip() != source_revision:
        raise ProvenanceError(
            "policy manifest source_revision must be the full committed Git revision"
        )
    ancestor = _git(
        repo_root,
        "merge-base",
        "--is-ancestor",
        source_revision,
        run_head,
    )
    if ancestor.returncode != 0:
        raise ProvenanceError(
            "policy manifest source_revision is not an ancestor of the run HEAD"
        )

    changed = _git_output(
        repo_root,
        "diff",
        "--name-only",
        f"{source_revision}..{run_head}",
        "--",
    ).splitlines()
    unexpected = sorted(path for path in changed if path != manifest_relative)
    if unexpected:
        raise ProvenanceError(
            "only the committed policy manifest may change after source_revision; "
            "unexpected committed paths: " + ", ".join(unexpected)
        )

    expected_manifest = build_policy_manifest(
        config,
        source_revision=source_revision,
    )
    if manifest != expected_manifest:
        mismatched = sorted(
            key
            for key in set(manifest).union(expected_manifest)
            if manifest.get(key) != expected_manifest.get(key)
        )
        raise ProvenanceError(
            "policy manifest policy hashes or specifications do not reproduce; "
            "mismatched sections: " + ", ".join(mismatched)
        )

    return FrozenRunProvenance(
        repo_root=repo_root,
        manifest_path=manifest_path,
        run_head=run_head,
        source_revision=source_revision,
        clean_before_run=True,
    )


def _is_frozen(config: dict[str, Any]) -> bool:
    return str(config.get("run_status", "")).lower().startswith("frozen")


def _require_git_repository(path: Path) -> Path:
    completed = _git(path.resolve(), "rev-parse", "--show-toplevel")
    if completed.returncode != 0:
        raise ProvenanceError(
            f"{path.resolve()} is not inside a Git repository; initialize and commit "
            "the benchmark implementation before generating frozen artifacts"
        )
    return Path(completed.stdout.strip()).resolve()


def _require_clean_worktree(repo_root: Path, *, action: str) -> None:
    status = _git_output(
        repo_root,
        "status",
        "--porcelain=v1",
        "--untracked-files=all",
    )
    if status:
        preview = "; ".join(status.splitlines()[:5])
        raise ProvenanceError(
            f"Git worktree must be clean before attempting to {action}; "
            f"commit or stash all tracked and untracked changes ({preview})"
        )


def _git_head(path: Path) -> str | None:
    """Return the containing repository's committed revision, if available."""

    completed = _git(path.resolve(), "rev-parse", "HEAD")
    if completed.returncode != 0:
        return None
    revision = completed.stdout.strip()
    return revision or None


def _git(repo_root: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *arguments],
        cwd=repo_root,
        check=False,
        capture_output=True,
        text=True,
    )


def _git_output(repo_root: Path, *arguments: str) -> str:
    completed = _git(repo_root, *arguments)
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip() or "unknown Git error"
        raise ProvenanceError(
            f"Git command failed (`git {' '.join(arguments)}`): {detail}"
        )
    return completed.stdout.strip()


def _smoke() -> int:
    game = pyspiel.load_game("kuhn_poker")
    equilibrium = solve_cfr_plus(game, 100)
    aggressive = mix_tabular_policies(
        equilibrium,
        make_archetype_policy(game, "aggressive"),
        0.8,
    )
    catalog = {
        name: mix_tabular_policies(
            equilibrium,
            make_archetype_policy(game, name),
            0.65,
        )
        for name in ("aggressive", "passive", "loose", "tight", "uniform")
    }
    observations = collect_action_observations(
        game,
        aggressive,
        opponent_player=1,
        num_hands=50,
        seed=17,
        mode="full-audit",
        acting_policies=[equilibrium, aggressive],
    )
    posterior = FiniteTypePosterior(
        game,
        catalog,
        opponent_player=1,
        likelihood_floor=1e-12,
    ).update(observations[:10])
    response = best_response_policy(game, posterior.mean_policy(), player_id=0)
    safe = max_safe_response_weight(
        game,
        equilibrium,
        response,
        player_id=0,
        risk_budget=0.05,
        opponent_policy=aggressive,
        tolerance=1e-4,
    )
    baseline = policy_metrics(game, equilibrium, 0, equilibrium, aggressive)
    if safe.metrics.security_gap > 0.05 + 1e-10:
        raise AssertionError("safe response exceeded its declared risk budget")
    print(
        json.dumps(
            {
                "status": "ok",
                "observations": min(10, len(observations)),
                "posterior": posterior.probabilities,
                "response_weight": safe.weight,
                "gain_over_equilibrium": safe.metrics.expected_value
                - baseline.expected_value,
                "security_gap": safe.metrics.security_gap,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
