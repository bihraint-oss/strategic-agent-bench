# Development pilot notes

These artifacts are retained as transparent development diagnostics. They are **not** the frozen v0.1 evaluation and must not be used for a résumé or benchmark claim.

## What was run

- 384 normalized result rows: 192 each for Kuhn and Leduc poker.
- Four pure, in-catalog simulated opponents: aggressive, passive, loose, and tight.
- Both player seats, one random seed (`11`), and observation counts `0`, `10`, and `25`.
- Risk budgets `0.05` and `0.20`.
- The centralized-log `full-audit` observation mode, also selected for frozen v0.1 after the showdown-selection audit.
- 1,000 CFR+ iterations for Kuhn and 100 for Leduc.

The recorded CFR+ reference exploitability was `0.0000874` for Kuhn and `0.0134160` for Leduc; corresponding NashConv values were `0.0001747` and `0.0268320`. These are finite-iteration approximate reference policies.

## Descriptive results

Mean `safe_posterior_br` gain over the CFR+ reference, averaged over four opponents and two seats (`n=8` matched rows per cell):

| Game | Risk budget | 0 observations | 25 observations | Descriptive change |
| --- | ---: | ---: | ---: | ---: |
| Kuhn | 0.05 | 0.0288 | 0.0444 | +54% |
| Kuhn | 0.20 | 0.1146 | 0.1542 | +35% |
| Leduc | 0.05 | 0.0177 | 0.0402 | +127% |
| Leduc | 0.20 | 0.0609 | 0.1484 | +144% |

All 96 recorded `safe_posterior_br` rows were inside their declared risk budgets; the maximum value of `security_gap - risk_budget` was `-1.47e-5`. This checks the policies returned in that run only. It does not validate unobserved points along the mixture path or establish statistical safety for another population.

## Why these are not formal results

1. The artifacts were produced before the current full-interval, non-monotonic-safe grid audit and boundary-refinement implementation. They must be regenerated with the current code.
2. The four opponents are pure in-catalog types rather than the eight frozen composite evaluation policies.
3. There is only one simulation seed and four opponent clusters. The displayed clustered intervals therefore do not support broad population inference.
4. `full-audit` reveals all opponent information-state/action pairs after simulated hands and applies only to centralized simulator logs. A naive showdown-only filter was rejected because its outcome-dependent selection would require a conditioned likelihood.
5. The percentage changes above divide by small baseline gains and are descriptive ratios, not hypothesis-test results.

The raw rows, machine-readable metadata, summaries, and figures remain alongside this note so the development trajectory is auditable.
