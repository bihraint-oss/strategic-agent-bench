# v0.1.0 claim gate

Status: **passed**

This file separates evidence produced by the clean frozen run from evidence that only exists after publishing to GitHub.

| Gate | Evidence | Status |
| --- | --- | --- |
| Protocol and endpoints fixed before evaluation | `docs/experiment_protocol.md` at implementation commit `a8963bb` | pass |
| Frozen population committed before evaluation | `policy-manifest.json`, implementation `a8963bb`, manifest/run commit `55086b2` | pass |
| No implementation change between source and run | provenance preflight allowed only the committed manifest | pass |
| Complete result matrix | 3,072 / 3,072 expected unique rows | pass |
| Finite and unique data | no non-finite values, duplicate keys, missing rows, or unexpected rows | pass |
| Safety invariant | 0 / 768 `safe_posterior_br` and 0 / 1,536 all-safe violations | pass |
| Pre-specified H1 | 50-observation gain CI above zero in all four game × budget cells | pass |
| Pre-specified H2 | paired 0→50 gain-delta CI above zero in all four cells | pass |
| Tests and deterministic smoke | 57 tests, 85% coverage, Ruff, smoke; [GitHub Actions](https://github.com/bihraint-oss/strategic-agent-bench/actions) | pass |
| Raw artifacts and checksums | `artifacts/frozen-v0.1/`, `SHA256SUMS` | pass |
| Versioned publication | [v0.1.0 release](https://github.com/bihraint-oss/strategic-agent-bench/releases/tag/v0.1.0) | pass |
| One-command small reproduction | `make reproduce-small` | pass |
| Exact full-run source | `frozen-v0.1-run` tag | pass |
| Limitations and responsible-use scope | frozen report and README | pass |

The permitted résumé summary is:

> Built an exact full-tree benchmark for risk-bounded opponent adaptation in Kuhn and Leduc poker. Across eight frozen simulated opponent clusters, both seats, and three seeds, 50 observations increased safe gain by 38.0%–75.5% versus the zero-observation prior across all four pre-specified game × budget cells; every paired opponent-clustered 95% interval for the absolute change was above zero, with 0/768 safety-budget violations.

This statement applies only to the committed synthetic population and centralized `full-audit` observation model. It is not a claim about human opponents, full-scale no-limit hold'em, real-money profitability, or real-time assistance.
