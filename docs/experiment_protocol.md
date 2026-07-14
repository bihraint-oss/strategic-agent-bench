# Frozen-evaluation protocol

Status: **frozen local evaluation complete; remote CI and release pending**  
Protocol version: `0.1`  
Primary implementation: OpenSpiel 2.0

## Research question

Can a policy use limited observations of a non-equilibrium opponent to recover exploitable value while keeping its exact worst-case loss within a declared budget relative to the same CFR+ baseline?

This protocol separates two questions:

1. **Adaptation:** does the learned response gain value against the held-out simulated opponent?
2. **Safety:** how much worst-case value is sacrificed to obtain that gain?

Winning a sampled match is not a primary endpoint because poker returns are high variance and can hide an exploitable policy.

## Methods under test

- `equilibrium`: approximate-equilibrium CFR+ baseline.
- `posterior_br`: unrestricted best response to the posterior-mean opponent policy.
- `oracle_br`: unrestricted best response to the true evaluation policy. It is a privileged upper reference for expected value against that known policy, not a deployable method.
- `safe_posterior_br`: the posterior response direction, behaviorally mixed with the CFR+ baseline under the configured security-gap budget.
- `safe_oracle_br`: the oracle response direction under the same path search and budget. It is a privileged path reference, **not** the global optimum over all policies satisfying the constraint and not a general upper bound on constrained policies.

## Safe-path search

A behavioral mixture changes action probabilities at potentially several information states on one trajectory. Terminal reach probabilities are therefore polynomial, rather than affine, in the response weight; the worst-case value is a lower envelope of those functions. The security gap along the equilibrium-to-response path is consequently not assumed to be monotone.

For each path, the implementation:

1. evaluates weight `1.0` directly and returns it if feasible, because it is the largest possible weight;
2. otherwise audits a uniform grid over `[0, 1]` (17 points by default; the frozen v0.1 config uses 33);
3. identifies every audited feasible-to-infeasible transition;
4. refines each such right-boundary bracket while preserving a full-tree-evaluated feasible left endpoint; and
5. returns the largest evaluated feasible candidate found.

The returned policy is verified against the exact game tree and must satisfy `security_gap <= risk_budget` up to floating-point comparison tolerance. Global maximality is resolution-limited: with grid spacing `h = 1 / (audit_points - 1)`, every connected feasible interval wider than `h` contains an audit point, but a narrower interval or isolated feasible point can be missed. A detected boundary bracket is refined to at most `max(search_tolerance, h / 2^max_iterations)`.

## Hypotheses

- **H1 — value at 50 observations:** `safe_posterior_br` has positive gain over `equilibrium` at 50 observations.
- **H2 — learning from 0 to 50 observations:** its paired gain over equilibrium increases from 0 to 50 observations.
- **H3 — safety:** every `safe_posterior_br` evaluation remains within numerical tolerance of the declared security-gap budget.
- **H4 — trade-off:** `posterior_br` gains more against some opponents but has a larger worst-case security gap than the matched safe response.

H1 and H2 are evaluated separately for all four pre-specified `(game, risk_budget)` cells: Kuhn/0.05, Kuhn/0.20, Leduc/0.05, and Leduc/0.20. No post-run cell selection or cross-game aggregate is claim-bearing. A cell supports H1 only when its opponent-clustered 95% interval for gain at 50 observations lies above zero; it supports H2 only when the paired 0-to-50 gain-delta interval lies above zero. Every cell is reported whether supported, inconclusive, or contradicted. H3 is an implementation invariant and must pass before any result is released.

The frozen run supported H1 and H2 in all four cells and passed H3 with zero violations. Exact estimates, intervals, provenance, and limitations are reported in [`artifacts/frozen-v0.1/REPORT.md`](../artifacts/frozen-v0.1/REPORT.md).

## Games and solver baseline

The v0.1 candidate uses `kuhn_poker` and `leduc_poker`. The CFR+ iteration count is part of the committed config. Every report must include the baseline solver's own exploitability; results must not describe an approximate CFR policy as an exact Nash equilibrium.

Exact expected values and worst-case values are computed over the complete game tree. Monte Carlo hands are used only to obtain opponent-action observations.

## Opponent model and frozen simulated population

The finite posterior catalog contains perturbations of the same CFR+ table toward `uniform`, `aggressive`, `passive`, `loose`, and `tight` semantic policies. The candidate evaluation population in `configs/frozen-v0.1.yaml` contains eight fixed behavioral mixtures of four stronger component policies: aggressive, passive, loose, and tight.

The eight mixture-weight vectors were sampled once from `Dirichlet(alpha=[0.6, 0.6, 0.6, 0.6])` with NumPy seed `20260714`, then written explicitly into the config as `mix_01` through `mix_08`. This makes the population deterministic and composite relative to the finite pure-type catalog.

It is still a designed simulation population derived from the same archetype families. It does not establish robustness to human behavior, independently created bots, broader misspecification, distribution shift, or full-scale no-limit hold'em. “Held out” in v0.1 means excluded as exact catalog entries; it does not mean real-world out-of-distribution data.

Before the frozen run, the policy manifest must record:

- the config hash, generation seed, and code commit;
- component policies and explicit mixture weights;
- game and supported seats; and
- a content hash of every baseline, catalog, and evaluation tabular policy.

No evaluation opponent may be removed because a method performs poorly on it.

## Observation contract

Two observation mechanisms are defined separately:

- `full-audit`: all opponent information-state/action pairs are available after a simulated hand. This models centralized offline logs.
- `showdown-only`: actions are retained only for hands in which private information is revealed. This induces outcome-dependent selection; it is a diagnostic sampler only until the posterior likelihood is explicitly conditioned on hand visibility.

Frozen v0.1 selects `full-audit`, so its inference is valid for centralized simulator logs but must not be described as a live opponent model or ordinary poker hand history. No Bayesian-learning claim is made from the current naive `showdown-only` filter.

## Metrics

For player policy \(\pi\), CFR+ reference \(\pi_0\), and evaluation opponent \(\sigma\):

- expected value: \(V(\pi, \sigma)\);
- worst-case value: \(W(\pi)=\min_{\sigma'} V(\pi, \sigma')\), computed using an exact best response;
- security gap: \(\max(0, W(\pi_0) - W(\pi))\);
- gain over equilibrium: \(V(\pi,\sigma)-V(\pi_0,\sigma)\);
- oracle-gain capture: gain divided by the matched unrestricted `oracle_br` gain against the same evaluation policy.

The `oracle_gain_capture` denominator is therefore a true upper reference for value against the fixed evaluation opponent and remains identical across risk budgets. `safe_oracle_br` is reported separately as a same-budget path comparison; it is not used as the capture denominator and must not be interpreted as a global constrained optimum. Security gap is relative to the same approximate CFR+ reference, so the reference has exactly zero incremental gap by definition.

## Experimental unit and uncertainty

The base unit is `(opponent, seat, seed)`. Both seats are always evaluated. Values at different observation budgets for the same unit are paired.

Final uncertainty uses an opponent-clustered paired bootstrap:

1. sample held-out simulated opponents with replacement;
2. retain all seats, seeds, budgets, and methods for each sampled opponent;
3. compute the paired method difference; and
4. report the point estimate and percentile 95% interval.

The final report includes the number of independent simulated opponents, seeds, seats, and sampled hands. It does not treat individual actions or game-tree nodes as independent observations. With only eight designed opponent clusters, intervals characterize this frozen simulation population; they do not quantify uncertainty over real poker opponents.

## Claim gate

A homepage or résumé performance statement requires all of the following:

1. protocol, frozen config, and policy manifest committed before the run;
2. all invariant, unit, and integration tests passing in CI;
3. raw per-unit CSV/JSONL and config included in a versioned release;
4. H1 effect size with an opponent-clustered paired 95% interval;
5. H3 verified for every row, including numerical tolerance;
6. negative results, excluded runs, and runtime disclosed;
7. one-command `reproduce_small` and exact artifact recomputation; and
8. regenerated artifacts using the current audited path search and unrestricted oracle-gain semantics.

Until remote CI and the versioned release complete, README language must distinguish the passed local evaluation gate from the still-pending publication gate.

## Known limitations

- Kuhn and Leduc are intentionally tractable abstractions, not full no-limit Texas Hold'em.
- The evaluation mixtures share their archetype families with the posterior catalog; this is controlled mixture misspecification, not broad out-of-distribution generalization.
- A finite opponent catalog can be misspecified, and eight designed clusters provide limited population diversity.
- The audited safe-path search certifies the returned policy's measured gap but can miss feasible regions narrower than its grid resolution.
- `safe_oracle_br` is path-constrained and privileged, not the globally best safe policy.
- CFR+ is approximate at finite iterations.
- Simulation results do not imply profitability or safety in real-money poker.
- LLM policy-building is a later, separately budget-matched track; no LLM claim is part of v0.1.
