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
Price is the sum of cash flows discounted at zero rate plus a flat spread, continuously compounded. The model works in spread space; bisection inverts price to spread.

Pipeline: synthetic market -> baseline -> features -> quantiles -> conformal -> flags. Training (days 60-319), calibration (320-399) and test (400-503) are time ordered.

Baseline: spread = current rating median x weighted mean of past trade-to-rating-median ratios. Weights favour same bond and issuer, recency, similar tenor and size.

Conformal score: distance outside the raw quantile range divided by its width, grouped by staleness. The flag uses absolute interval width and evidence count.

Date-sorted NumPy arrays and binary search give point-in-time windows.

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
| Baseline MAE, true spread (bps) | 20.1 | 16.6 |
| Model MAE (bps) | 15.6 | 13.5 |
| Next-trade coverage, target 90% | 89.8% | 89.7% |
| True-spread coverage | 98.4% | 98.7% |
| MAE reliable / wide / refer (bps) | 10.7 / 21.5 / 47.9 | 9.9 / 21.2 / 33.5 |

Data: 500 bonds, 100 issuers, 504 weekdays. Baseline valuation: 0.66 ms (baseline scoring, candidate laptop). Cold Docker build plus run: 237 s on the same laptop, above the 180 s target; the model run took 39 s.

Stress (seed 42; first 10 trading days / remainder). Shock, noise and thinning start at day 450; unseen issuers (10%, history hidden) are scored from day 400.

| Scenario | Adaptive coverage % | Model MAE bps | Baseline MAE bps | Referred % |
|---|---|---|---|---|
| Normal | 87 / 90 | 17 / 15 | 23 / 19 | 6 / 7 |
| +200 bps shock | 44 / 100 | 142 / 34 | 151 / 40 | 57 / 99 |
| Extra noise | 67 / 87 | 18 / 16 | 23 / 19 | 8 / 26 |
| 70% fewer trades | 90 / 90 | 18 / 17 | 22 / 21 | 7 / 8 |
| Unseen issuers | 75 / 90 | 34 / 17 | 40 / 23 | 25 / 18 |

All 72 tests passed locally.

## 7. Trade-offs and Scalability Limits
- A sudden shock breaks coverage: 44% adaptive (static 27%) in the first 10 days. It then over-widens to 100% and refers 99%, safe but uninformative.
- Under extra noise, adaptive coverage recovers only to 87% (static 70%).
- Unseen issuers start at 75% coverage (only 32 trades).
- Ratings cover AAA to B; distressed and defaulted debt is out of scope.
- AAA coverage was 78.9% on seed 7; coverage is not guaranteed per rating.
- Seed 42 "refer" bonds: model did not beat baseline (47.9 vs 47.1).
- Unconstrained scikit-learn scored 14.9 vs 15.6 bps (seed 42).
- Intervals include trade noise: conservative for true spread.
- No holidays, defaults, rating changes, amortisation or optionality. Baseline weights untuned.

At 10x scale, per-valuation window scans and Python loops dominate. Remedy: precompute daily aggregates, index trades by issuer and sector, batch by date and parallelise across processes. Rolling calibration should move to incremental sorted windows.

## 8. AI Assistance Audit Log
Tool: Claude (Anthropic), for design, code, tests and this draft.
1. The spread solver accepted a zero price, since accrued interest made the target solvable. A failing edge-case test exposed it; non-positive prices are now rejected.
2. The AI plan assumed LightGBM allows monotone constraints with quantile loss. Its source forbids this; replaced with a smoothed pinball custom objective.
3. The first flag used width/spread, so "reliable" bonds had larger errors. Switched to absolute width; checked on a second seed.
