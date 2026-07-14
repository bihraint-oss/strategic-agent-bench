# Strategic Agent Bench

[![CI](https://github.com/bihraint-oss/strategic-agent-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/bihraint-oss/strategic-agent-bench/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/bihraint-oss/strategic-agent-bench)](https://github.com/bihraint-oss/strategic-agent-bench/releases)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

**Exact best-response safety gaps, opponent adaptation, and risk–reward evaluation for agents in imperfect-information games.**

This repository asks a narrower and harder question than “does the agent win a few poker hands?”:

> How much value can an adaptive policy extract from a non-equilibrium opponent while keeping its incremental security gap, measured relative to the same finite-iteration CFR+ reference, inside a declared budget?

The first release uses OpenSpiel's Kuhn and Leduc poker game trees. It compares an approximate-equilibrium CFR+ policy, posterior and perfect-information best responses, and risk-constrained response paths. Every reported policy is evaluated over the complete game tree; sampled hands are used only to learn the opponent model.

## Claim status

Frozen v0.1 passed the local integrity gate and GitHub CI. The claim-bearing run source, raw rows, checksums, and complete report are published; numbers under `artifacts/pilot/` remain development diagnostics.

## Evaluation contract

- **Primary safety metric:** exact full-tree security gap against a best response.
- **Primary adaptation metric:** exact expected value against a held-out simulated opponent.
- **Supporting metric:** fraction of the unrestricted oracle best-response gain recovered by the posterior response.
- **Fairness:** identical CFR baseline, opponent population, seats, seeds, observation budgets, and risk budgets for every matched comparison.
- **Uncertainty:** paired, opponent-clustered bootstrap intervals in the final report.
- **Scope:** simulation research only; no real-money play and no real-time assistance tooling.

## Methods

| Method | Opponent model | Role and safety |
| --- | --- | --- |
| `equilibrium` | none | approximate CFR+ reference |
| `posterior_br` | Bayesian type posterior | unrestricted learned response |
| `oracle_br` | true evaluation policy | unrestricted, privileged upper reference for value against that policy |
| `safe_posterior_br` | Bayesian type posterior | audited equilibrium-to-response path under an exact security-gap budget |
| `safe_oracle_br` | true evaluation policy | privileged reference on the same audited path and budget |

`safe_oracle_br` is not deployable and is **not** a global constrained optimum: it searches only the behavioral-mixture path between the CFR+ reference and the oracle response. `oracle_br`, by contrast, is the unrestricted best response and therefore the upper reference for value against the known evaluation policy.

The security gap along a behavioral-mixture path need not be monotone. The safe-response search therefore audits a uniform grid over the complete weight interval and refines every observed feasible-to-infeasible right boundary. It returns only a full-tree-evaluated feasible weight. Its safety check is exact up to numerical comparison tolerance, while its claim to the largest feasible weight is limited by grid resolution: a feasible interval narrower than one grid cell can be missed.

```mermaid
flowchart LR
    B["CFR+ reference policy"] --> S["Audited path search"]
    H["Sampled opponent hands"] --> P["Finite-type posterior"]
    P --> R["Posterior best response"]
    R --> S
    T["True evaluation policy (evaluation only)"] --> O["Oracle best response"]
    O --> SO["Audited oracle path"]
    S --> E["Exact full-tree value and security gap"]
    SO --> E
```

## Frozen v0.1 result

Across **all four pre-specified game × risk-budget cells**, 50 opponent observations improved the safe policy's mean gain over its zero-observation prior by **38.0%–75.5%**. Every opponent-clustered paired 95% interval for the absolute change was above zero.

| Game | Risk budget | Gain at 0 | Gain at 50 | Paired delta (95% CI) | Point change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kuhn | 0.05 | 0.02414 | 0.04237 | 0.01824 [0.00976, 0.02555] | +75.5% |
| Kuhn | 0.20 | 0.09290 | 0.13579 | 0.04289 [0.01993, 0.06416] | +46.2% |
| Leduc | 0.05 | 0.02223 | 0.03068 | 0.00846 [0.00320, 0.01366] | +38.0% |
| Leduc | 0.20 | 0.08078 | 0.11962 | 0.03885 [0.02059, 0.05923] | +48.1% |

The exact safety invariant had **0 / 768** violations for `safe_posterior_br` and **0 / 1,536** across both safe methods. The run contains 3,072 normalized rows over eight frozen opponent clusters, both seats, three seeds, four observation counts, two budgets, and two games; its benchmark phase took 363.97 seconds.

![Gain versus opponent observations](artifacts/frozen-v0.1/observations.png)

See the [frozen report](artifacts/frozen-v0.1/REPORT.md), [raw rows](artifacts/frozen-v0.1/results.csv), [integrity checks](artifacts/frozen-v0.1/integrity-validation.json), and [pre-run policy manifest](artifacts/frozen-v0.1/policy-manifest.json). The report includes all four cells, solver residuals, provenance, uncertainty, and limitations.

## Frozen population

`configs/frozen-v0.1.yaml` specifies two games, both seats, three random seeds, four observation budgets, two security budgets, and eight deterministic simulated evaluation opponents. The eight policies are fixed behavioral mixtures of aggressive, passive, loose, and tight archetype components. Their weights were sampled once from `Dirichlet(0.6, 0.6, 0.6, 0.6)` with NumPy seed `20260714` and are written explicitly in the config.

These mixtures are held out from the finite-type posterior catalog as composite policies, but they are generated from the same four archetype families. This tests controlled mixture misspecification, not generalization to human players, independently designed agents, or real poker populations.

v0.1 uses `full-audit` observations from centralized simulator logs. A naive showdown-only filter creates outcome-dependent selection and is not used for a Bayesian claim until its likelihood is explicitly conditioned on hand visibility.

## Reproduce

```bash
uv sync --extra dev
make reproduce-small
git checkout frozen-v0.1-run
uv run strategic-bench run \
  --config configs/frozen-v0.1.yaml \
  --output artifacts/frozen-v0.1
uv run strategic-bench summarize \
  --input artifacts/frozen-v0.1/results.csv
```

`make reproduce-small` is the deterministic CI-scale path. `frozen-v0.1-run` identifies the clean, manifest-only commit used for the claim-bearing run; the later result commit is deliberately outside that provenance gate. Solving Leduc and exactly auditing many response weights takes longer on CPU.

## Development pilot

The current pilot contains 384 rows across Kuhn and Leduc, four in-catalog opponents, both seats, one seed, three observation counts, and two risk budgets. Its `safe_posterior_br` rows stayed inside their recorded budgets, and mean gains increased descriptively from 0 to 25 observations in all four game/budget cells. Those files predate the current non-monotonic-safe search, use only four opponent clusters and one seed, and are not part of the frozen population. See [`artifacts/pilot/README.md`](artifacts/pilot/README.md) for the numbers and caveats; they must be regenerated before comparison with the frozen run.

## Repository layout

```text
src/strategic_bench/   benchmark, policies, posterior, metrics, CLI
configs/               development and frozen-candidate experiment inputs
tests/                 deterministic unit and integration tests
artifacts/pilot/       legacy development rows, summaries, and figures
```

## Planned extensions

1. Token-matched LLM policy builders with single-agent and role-specialized scaffolds.
2. Duplicate-deal head-to-head evaluation and block-bootstrap confidence intervals.
3. PokerBench action-regret track, clearly separated from exact small-game exploitability.

## License

Apache-2.0. OpenSpiel is used under its own Apache-2.0 license.
