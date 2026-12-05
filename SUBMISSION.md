# Submission Header: Problem 2 - Illiquid Asset Valuation & Uncertainty Calibration
- Candidate Name: Dev Arun
- Institution & Roll Identifier: Vellore Institute of Technology | 23BCT0105
- GitHub Repository Link: https://github.com/Devvv118/yubi-challenge-asset-valuation
- Target Commit Hash: [CODE COMMIT SHA]

## 1. Problem Definition
Most bonds rarely trade, so the last price is stale or missing. The engine must estimate a price and state how far to trust it.

## 2. Solution Approach and Use Case
A credit analyst:
1. Finds the bond in the explorer.
2. Reads price, spread and a range targeting 90% coverage of the next trade.
3. Checks the comparable trades.
4. Acts on the flag: **reliable**, **wide uncertainty** or **refer to human**.

Decisions:
- **Baseline plus ML correction:** explainable comparables, smaller learning target.
- **Boosting over deep learning:** suits sparse tabular data; supports monotone constraints.
- **Conformal over Bayesian:** distribution-free, but weaker under regime change.
- **Synthetic data:** known true spread makes error measurable; it proves nothing about real markets.

## 3. User Interface
`python -m src.cli.build_ui` writes a serverless HTML explorer: filters, search, sorting, range bars, comparables.

## 4. System Architecture and Technical Approach
Market, baseline, 13 features, model, calibration, flags; constants in `README.md`.

- **Pricing:** clean = Σ CFᵢ·e^−(z(tᵢ)+s)tᵢ − accrued; 30/360, ACT/365F, ACT/ACT. Bisection solves spread s from price.
- **Market:** autoregressive market, sector and issuer factors drive hidden spreads (500 bonds, 504 weekdays). Only sparse, noisy trades are observed.
- **Baseline:** current rating median × weighted mean of past trade-to-median ratios (issuer, recency, tenor, size), so stale trades move with the market.
- **Model:** LightGBM predicts 5/50/95% quantiles of spread/baseline − 1.
- **Calibration:** score = max(q₅−y, y−q₉₅)/(q₉₅−q₅). Its conformal quantile over 80 days, grouped by staleness, rescales the range. Daily, α ← α + 0.01(0.1 − miss rate).
- **Flags:** absolute width percentiles; fewer than 3 effective comparables is referred.
- **Runtime:** date-sorted NumPy arrays with binary-searched windows.


## 5. Invariants, Concurrency and Edge Conditions
- Valuations use only earlier-dated trades; today's outcomes reach the calibrator afterwards.
- Hidden truth never reaches the model.
- Price falls as spread rises; the two round-trip.
- Quantiles never cross; the point estimate stays inside its range.
- Model quantiles are non-decreasing in rating and gap features, other inputs fixed (not guaranteed for conformal bounds).
- Single-threaded and seeded for reproducibility.

77 tests cover month ends, stub periods, invalid prices, missing comparables, matured bonds, input order, lookahead and stress transforms.

## 6. Empirical Benchmarks
Docker on WSL2, 4 logical CPUs, ~3 GB, Python 3.12.10, LightGBM 4.5.0, synthetic data.

**10 unseen seeds**, mean [95% t-interval]:
- Error vs true spread: baseline 22.0, model 17.6 [15.9-19.2] bps.
- Error reduction 20.2% [18.3-22.1]; model wins 10/10.
- Next-trade coverage 90.1% [89.8-90.4].
- True-spread coverage 97.3%; median width 67.5 bps.

**Seed 42** (development, default run):
- Coverage: raw 88.0%, static 89.0%, adaptive 89.8%.
- Targets 70/80/95% achieve 69.6/79.8/94.7%.
- Block-bootstrap error improvement: 4.5 bps [3.6-5.2].
- Error by flag: reliable 10.7, wide 21.5, referred 47.9 bps.
- Baseline error 20.9 bps, versus last trade 24.7, rating median 28.1 (from day 60).

**Performance:**
- End-to-end quote: p50 5.5, p95 8.5, p99 10.5 ms.
- 500-bond batch: 1,101 bonds/s (6.7× one-by-one).

**Stress, 3 unseen seeds** (adaptive; first 10 days → after):

| Scenario | Coverage % | Referred % |
|---|---|---|
| Normal | 90.6 → 90.5 | 7 → 8 |
| +200 bps shock | 47.0 → 99.9 | 57 → 98 |
| Extra noise | 72.8 → 86.2 | 10 → 30 |
| 70% fewer trades | 91.7 → 90.5 | 8 → 11 |
| Unseen issuers | 90.2 → 91.0 | 7 → 6 |

## 7. Trade-offs and Scalability Limits
- **Shock:** coverage collapses, then over-widens; regime detection is needed.
- **Weak slices:** unseen issuers, worst seed 80% early; AAA 78.9% (development seed 7); referred bonds gain nothing from the model (seed 42: 47.9 vs 47.1 bps).
- **Monotonicity:** sensible behaviour; an earlier unconstrained scikit-learn model had lower error (14.9 vs 15.6 bps).
- **10× bonds:** baseline median latency rose 0.6 → 7.8 ms (about 12×) from window scans. Proposed: precomputed rating medians, issuer/sector indexes, date batching, parallel dates.
- **Excluded:** holidays, defaults, optionality.

## 8. AI Assistance Audit Log
Tool: Claude (Anthropic), for design, code, tests, write-up.
1. The spread solver accepted a zero price, since accrued interest made it solvable. An edge-case test exposed this; non-positive prices are now rejected.
2. The AI plan assumed LightGBM allows monotone constraints with quantile loss. Its source forbids this; replaced with a smoothed pinball objective.
3. The first flag used width/spread, so "reliable" bonds had larger errors. Switched to absolute width; since seed 42 test results prompted this, verified on seed 7.
