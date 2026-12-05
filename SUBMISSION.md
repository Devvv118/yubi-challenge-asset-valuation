# Submission: Problem 2 - Illiquid Asset Valuation & Uncertainty Calibration
- Candidate Name: Dev Arun
- Institution & Roll Identifier: Vellore Institute of Technology | 23BCT0105
- GitHub Repository Link: https://github.com/Devvv118/yubi-asset-valuation
- Target Commit Hash: [CODE COMMIT SHA]

## 1. Problem Definition
Price fixed-income instruments that rarely trade, and state honestly how uncertain each price is.

## 2. Solution Approach and Use Case
1. The user picks a bond and sees price, spread, a range, comparables and a flag.
2. A comparable-bond baseline moves stale trades with the rating-level market.
3. Monotone quantile LightGBM corrects the baseline.
4. Grouped, adaptive conformal calibration targets 90% coverage.

Trade-offs: boosting over deep learning (sparse data); conformal over Bayesian (distribution-free, weaker under regime change); synthetic data (known truth, no market proof).

## 3. User Interface
`python -m src.cli.build_ui` builds a self-contained HTML explorer with search, flag filter and comparables.

## 4. System Architecture and Technical Approach
Flow: `market` → `valuation` → `evaluation`/`ui`.

- **Pricing:** clean price = Σ CFᵢ·e^−(z(tᵢ)+s)tᵢ − accrued; three day counts; bisection inverts price to spread s.
- **Market:** autoregressive market, sector and issuer factors create hidden spreads; only sparse, noisy trades are observed.
- **Baseline:** rating median × weighted trade-to-median ratios (issuer, recency, tenor, size).
- **Model:** monotone LightGBM quantiles correct the baseline using 13 features; suits sparse tabular data.
- **Calibration:** width-scaled conformal scores, grouped by staleness, rolling and adaptive.
- **Decision:** interval width and evidence give reliable / wide / refer.
- **Runtime:** date-sorted NumPy arrays and binary search; train, calibrate, test in time order.

## 5. Invariants, Concurrency and Edge Conditions
- Valuations use only trades dated before the valuation day.
- Hidden truth and liquidity never reach the model.
- Price falls as spread rises; price and spread round-trip.
- Quantiles never cross; the point estimate stays inside its range.
- Quantiles are non-decreasing in rating, own-trade gap and level gap, other inputs fixed (not guaranteed for conformal bounds).
- Single-threaded and seeded.

Tested edge cases: month ends, stub periods, invalid prices, no comparables, matured bonds, input order, future-data tampering.

## 6. Empirical Benchmarks
| Test period | Seed 42 | Seed 7 |
|---|---|---|
| Baseline / model MAE, true spread (bps) | 20.1 / 15.6 | 16.6 / 13.5 |
| Next-trade coverage: raw / static / adaptive (%) | 88.0 / 89.0 / 89.8 | 85.9 / 89.3 / 89.7 |
| True-spread coverage (%) | 98.4 | 98.7 |
| Median adaptive width (bps) | 63.9 | 63.3 |
| MAE reliable / wide / refer (bps) | 10.7 / 21.5 / 47.9 | 9.9 / 21.2 / 33.5 |

MAE from day 60, seed 42 (bps): baseline 20.9, last trade 24.7, rating median 28.1. Baseline valuation: 0.66 ms. Python 3.12.10, LightGBM 4.5.0, single thread.

Stress, seed 42 (first 10 days / after):

| Scenario | Adaptive coverage % | Model MAE | Baseline MAE | Referred % |
|---|---|---|---|---|
| Normal | 87 / 90 | 17 / 15 | 23 / 19 | 6 / 7 |
| +200 bps shock | 44 / 100 | 142 / 34 | 151 / 40 | 57 / 99 |
| Extra noise | 67 / 87 | 18 / 16 | 23 / 19 | 8 / 26 |
| 70% fewer trades | 90 / 90 | 18 / 17 | 22 / 21 | 7 / 8 |
| Unseen issuers | 75 / 90 | 34 / 17 | 40 / 23 | 25 / 18 |

Assumed constants (hand-set):

| Constant | Value | Why |
|---|---|---|
| Universe | 500 bonds, 100 issuers, 504 weekdays | Two-year |
| Rating spreads, AAA–B | 40, 65, 100, 170, 320, 520 bps | Credit |
| Rating mix | 8, 17, 27, 28, 13, 7% | Mid-grade |
| Zero curve | 6.4–7.2% | Upward |
| Term factor | 0.7+0.25 ln(1+years) | Tenor |
| Liquidity L | Beta(1.2, 3) | Illiquid-skewed |
| Liquidity premium | 40(1−L)² bps | Illiquidity |
| AR(1) φ/σ: market, sector, issuer, curve | .99/.015, .985/.010, .98/.025, .995/4bps | Persistence |
| Daily trade probability | 0.005+0.6L² | Sparsity |
| Bid-ask offset | ±(3+15(1−L)) bps | Side |
| Trade noise | 4(3−2L) bps × t(4) | Fat-tailed |
| Trade size | Lognormal, median 5M, σ=1 | Skewed |
| Baseline windows | level 20, lookback 180, half-life 20 days | Recency |
| Weights: bond, issuer, sector, rating, adjacent | 8, 3, 1, 0.4, 0.1 | Closeness |
| Tenor scale; size cap | 0.5 log-years; 2× | Damping |
| Split: train, calibrate, test | days 60–319, 320–399, 400–503 | No-leakage |
| LightGBM | 300 rounds, 15 leaves, rate .05, min leaf 100 | Regularisation |
| Pinball smoothing, Hessian | 0.1, 0.25 | Stability |
| Conformal window, min group, γ | 80 days, 100, 0.01 | Adaptivity |
| Adaptive α bounds; width floor | 0.01–0.5; 1 bp | Safety |
| Staleness cuts | 5, 30 days | Grouping |
| Flag width percentiles | 80th, 95th | Triage |
| Refer if effective comparables | <3 | Evidence |
| Stress: shock, noise, retention | +200 bps, 20 bps × t(3), 30% | Severity |
| Stress onset; hidden issuers | day 450; 10% (from 400) | Unseen |

## 7. Trade-offs and Scalability Limits
- Shock: coverage falls to 44%, then over-widens (99% referred).
- Weak slices: unseen issuers 75% initially (32 trades); AAA 78.9% (seed 7); seed 42 "refer" model trails baseline (47.9 vs 47.1 bps).
- Monotonicity costs accuracy: 15.6 vs 14.9 bps unconstrained.
- Excludes holidays, defaults, rating changes, optionality.
- At 10x, Python window scans dominate: precompute daily aggregates, index by issuer, parallelise by date.

## 8. AI Assistance Audit Log
Tool: Claude (Anthropic), for design, code, tests and this draft.
1. The spread solver accepted a zero price, since accrued interest made the target solvable. A failing edge-case test exposed it; non-positive prices are now rejected.
2. The AI plan assumed LightGBM allows monotone constraints with quantile loss. Its source forbids this; replaced with a smoothed pinball custom objective.
3. The first flag used width/spread, so "reliable" bonds had larger errors. Switched to absolute width; checked on a second seed.
