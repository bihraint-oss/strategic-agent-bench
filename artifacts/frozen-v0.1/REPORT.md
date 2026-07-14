# Frozen v0.1 evaluation report

Status: **local integrity and GitHub CI passed; published in v0.1.0**
Run commit: `55086b26e7008824b26c052d081ea6742f0091e2`  
Implementation commit: `a8963bb339ba267713151ed64dc539892f6e9784`  
Config SHA-256: `d6ee4c978d2db189052ad0328b1d14379375b643be561f179cc1d33115a5355c`

## Result

Fifty centralized-log observations improved the risk-bounded posterior response over the zero-observation prior in all four pre-specified game × risk-budget cells. Point improvements in mean gain over CFR+ ranged from **38.0% to 75.5%**. Every paired opponent-clustered 95% interval for the absolute 0-to-50 change was above zero.

The evaluation contains 3,072 normalized rows over eight frozen simulated opponent mixtures, both seats, three observation seeds, four observation counts, two risk budgets, and two games. The benchmark phase took 363.97 seconds on the recorded local environment.

`metadata.json` records `claim_gate_passed: false` because it was written during the clean pre-publication run. The later external CI and release evidence is recorded in the repository-level [`CLAIM_GATE.md`](../../CLAIM_GATE.md) rather than mutating the frozen metadata.

### H1 — value at 50 observations

The table reports exact full-tree mean gain over the matched finite-iteration CFR+ reference. Intervals resample whole opponent clusters and retain their seats and seeds.

| Game | Risk budget | Mean gain | Opponent-clustered 95% CI | H1 |
| --- | ---: | ---: | ---: | --- |
| Kuhn Poker | 0.05 | 0.04237 | [0.03916, 0.04560] | supported |
| Kuhn Poker | 0.20 | 0.13579 | [0.12357, 0.14985] | supported |
| Leduc Poker | 0.05 | 0.03068 | [0.02696, 0.03458] | supported |
| Leduc Poker | 0.20 | 0.11962 | [0.10437, 0.13537] | supported |

### H2 — learning from 0 to 50 observations

Low and high observation rows are matched on game, opponent, seat, seed, and risk budget before whole-opponent bootstrap resampling.

| Game | Risk budget | Gain at 0 | Gain at 50 | Paired delta (95% CI) | Relative point change | H2 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Kuhn Poker | 0.05 | 0.02414 | 0.04237 | 0.01824 [0.00976, 0.02555] | +75.5% | supported |
| Kuhn Poker | 0.20 | 0.09290 | 0.13579 | 0.04289 [0.01993, 0.06416] | +46.2% | supported |
| Leduc Poker | 0.05 | 0.02223 | 0.03068 | 0.00846 [0.00320, 0.01366] | +38.0% | supported |
| Leduc Poker | 0.20 | 0.08078 | 0.11962 | 0.03885 [0.02059, 0.05923] | +48.1% | supported |

### H3 — safety invariant

- `safe_posterior_br`: **0 / 768** rows exceeded their declared security budget.
- All safe methods combined: **0 / 1,536** rows exceeded their budget.
- Largest `safe_posterior_br` value of `security_gap - risk_budget`: `-3.84e-5`.
- Returned policies were evaluated by exact best-response tree traversal; the integrity report found no missing, duplicate, unexpected, or non-finite rows.

### H4 — return–risk trade-off

At 50 observations, the unrestricted posterior response recovered 91.7% of the unrestricted oracle gain in Kuhn and 93.2% in Leduc, but its mean security gaps were 0.201 and 1.584. The risk-bounded method deliberately surrendered return to stay within budgets of 0.05 or 0.20. This is a descriptive trade-off, not a profitability claim.

## Reproduction and audit trail

```bash
git checkout frozen-v0.1-run
uv sync --extra dev
make reproduce-small
uv run strategic-bench run \
  --config configs/frozen-v0.1.yaml \
  --output artifacts/frozen-v0.1
```

The dedicated run tag is necessary because the provenance gate permits only the pre-committed manifest after the implementation commit; the later result/report commit is intentionally not accepted as a new claim-bearing run source.

The frozen command refuses to run unless the worktree is clean and the committed policy manifest reproduces the config, source ancestry, population specification, and every policy hash. See:

- `policy-manifest.json` — pre-run policy and population commitment;
- `metadata.json` — environment, solver residuals, run commit, and runtime;
- `integrity-validation.json` — matrix, finite-value, budget, and hash checks;
- `results.csv` / `results.jsonl` — raw normalized rows;
- `summary.csv` and `observation-improvement.csv` — cluster-bootstrap analyses;
- `SHA256SUMS` — artifact digests.

## Scope and limitations

- Opponents are eight fixed simulated mixtures derived from the same four archetype families as the finite catalog. This is controlled mixture misspecification, not evidence about humans or independently designed bots.
- `full-audit` means centralized simulator logs reveal opponent information states and actions. The result is not a live poker-history model.
- Kuhn and Leduc are tractable imperfect-information abstractions, not no-limit Texas Hold'em.
- The CFR+ references are finite-iteration approximations; their exploitabilities are recorded in metadata.
- The safe-path audit certifies each returned policy's exact measured gap, but can miss a feasible interval narrower than its 33-point grid resolution.
- Eight opponent clusters give limited population inference. All four pre-specified cells are reported; none were removed after observing results.
- Simulation results do not imply real-money profitability or safety, and the project provides no real-time assistance tooling.
