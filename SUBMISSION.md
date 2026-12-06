# Submission Header: Problem 2 - Illiquid Asset Valuation & Uncertainty Calibration
- Candidate Name: Dev Arun
- Institution & Roll Identifier: Vellore Institute of Technology | 23BCT0105
- GitHub Repository Link: https://github.com/Devvv118/yubi-challenge-asset-valuation
- Target Commit Hash: de7d9c0a83cafc0e17bfc77f8b6a7629e3db4c7e (code commit)

## 1. Problem Definition
Most bonds rarely trade, leaving prices stale or missing. Estimate each and state how far to trust it.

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
`src.cli.build_ui` writes a serverless HTML explorer: filters, sorting, range bars, comparables. `src.cli.value_data --data <folder>` values user-supplied CSVs.

## 4. System Architecture and Technical Approach
Constants are in `README.md`.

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
- Quantiles never cross; estimates stay inside ranges.
- Model quantiles are non-decreasing in rating and gap features, other inputs fixed (not guaranteed for conformal bounds).
- Single-threaded and seeded for reproducibility.

97 tests cover month ends, stubs, invalid prices/files, missing comparables, maturity, input order, lookahead, stress and breaker.

## 6. Empirical Benchmarks
Docker on WSL2, 4 logical CPUs, ~3 GB, Python 3.12.10, LightGBM 4.5.0, synthetic data.

**10 unseen seeds**, mean [95% t-interval]:
- Error vs true spread: baseline 22.0, model 17.6 [15.9-19.2] bps.
- Reduction 20.2% [18.3-22.1]; wins 10/10.
- Next-trade coverage 90.1% [89.8-90.4].
- True-spread coverage 97.3%; median width 67.5 bps.

**Seed 42** (development, default run):
- Coverage: raw 88.0%, static 89.0%, adaptive 89.8%.
- Targets 70/80/95%: 69.6/79.8/94.7%.
- Block-bootstrap error improvement: 4.5 bps [3.6-5.2].
- Error by flag: reliable 10.7, wide 21.5, referred 47.9 bps.
- Baseline error 20.9 bps; last trade 24.7; rating median 28.1 (from day 60).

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

**Shock breaker** (off by default), 6 seeds, early coverage off → on: +100 bps 57→81%; +200 46→69; +400 44→57; −30 77→84; normal unchanged.

## 7. Trade-offs and Scalability Limits
- **Shock:** default coverage collapses, then over-widens. The breaker (excess one-sided misses → re-centre, recalibrate, refer) only mitigates: shock day unprotected, early coverage below 90%, more referrals.
- **Weak slices:** unseen issuers, early coverage 80% on the worst of seeds 101–103 and 75% on seed 42; AAA 78.9% (development seed 7); referred bonds gain nothing from the model (seed 42: 47.9 vs 47.1 bps).
- **Monotonicity:** an unconstrained scikit-learn model was more accurate (14.9 vs 15.6 bps).
- **10× bonds:** baseline median latency rose 0.6 → 7.8 ms (about 12×) from window scans. Proposed: precomputed rating medians, issuer/sector indexes, date batching, parallel dates.
- **Excluded:** holidays, defaults, options.

## 8. AI Assistance Audit Log
Tool: Claude, for design, code, tests, write-up.
1. Accrued interest let the spread solver accept a zero price. A test exposed it; now rejected.
2. The AI assumed LightGBM allows monotone quantile loss; its source forbids it. Used smoothed pinball loss.
3. A width/spread flag gave "reliable" bonds larger errors. Switched to absolute width; seed 42 prompted this, so verified on seed 7.
