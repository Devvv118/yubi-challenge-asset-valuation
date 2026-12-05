# Problem 2: Illiquid Asset Valuation & Uncertainty Calibration

Values bonds that rarely trade and reports a price, a price range that targets
90% coverage of the next trade, comparable trades and a confidence flag.
All data is synthetic. `SUBMISSION.md` is the short report; this file holds the
detail.

## Run
One command, builds the image and runs the pipeline end to end:

    make run

Without `make`:

    docker build --provenance=false -t yubi-challenge .
    docker run --rm yubi-challenge

| Command | What it does |
|---|---|
| `make run` | Build and run model training, calibration, testing and report tables |
| `make docker-test` | Test suite inside Docker |
| `make bench` | Performance and statistical validation report (add `BENCH=--quick` for a shorter run) |
| `make docker-time` | Time a no-cache build plus run against the 180 s limit (needs local Python and Docker) |
| `make test` | Test suite, local |
| `make local` | Data, baseline and model stages, local |
| `make stress` | Shock, noise, thin trading and unseen issuers |
| `make ui` | HTML valuation explorer |

Add `SEED=7` to use another seed. Without `make`, call the module, for example
`python -m src.cli.evaluate_model --seed 7`.

To keep the files a Docker run writes, mount `outputs/`:

    docker run --rm -v "${PWD}/outputs:/app/outputs" yubi-challenge python -m src.cli.benchmark

To build the HTML explorer with Docker, then open
`outputs/seed_42/ui/valuations.html` in a browser:

    docker run --rm -v "${PWD}/outputs:/app/outputs" yubi-challenge python -m src.cli.build_ui --out outputs

## Challenge requirements
| Requirement | How it is met |
|---|---|
| Problem 2: point estimates with confidence metrics | Price and spread, a range targeting 90% next-trade coverage, comparables and a confidence flag |
| Repository structure | `README.md`, `SUBMISSION.md`, `Dockerfile`, `src/`, `tests/` |
| One command, end to end on sample data, within 3 minutes | `make run`; a no-cache build plus run measured 137 s (depends on machine and network) |
| Dependency pinning | Exact versions for all Python packages, including indirect ones, in `requirements.txt`; Python 3.12.10 base image |
| Invariant verification | 77 automated tests: unit, edge-case and invariant ([table](#invariants-and-tests)) |
| Generalization to unseen and stressed data | No lookup tables; 10 unseen seeds and [stress scenarios](#dynamic-workloads-stress-on-3-unseen-seeds-101-103), including where coverage falls short |
| Statistically validated performance | Confidence intervals, block bootstrap, calibration curve, latency percentiles and throughput, with the environment stated |
| Technical write-up | `SUBMISSION.md`: the eight required sections within 800 words, including the AI assistance audit log |

## Local setup (Python 3.12.10, as in `.python-version` and the Dockerfile)
Windows (PowerShell):

    py -3.12 -m venv .venv
    .venv\Scripts\activate
    python -m pip install -r requirements.txt

Linux or macOS:

    python3.12 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt

LightGBM needs an OpenMP runtime: `libgomp1` on Debian/Ubuntu, `brew install libomp` on macOS.

## How it works
    synthetic market -> baseline -> features -> quantile model -> conformal bounds -> flags -> prices

1. **Pricing.** Dirty price is the sum of cash flows discounted at the zero rate
   plus a flat spread, continuously compounded. Clean price subtracts accrued
   interest. Day counts: 30/360, ACT/365F, ACT/ACT (ICMA). Bisection inverts
   price to spread. Modelling happens in spread space.
2. **Synthetic market.** Autoregressive market, sector and issuer factors move a
   hidden true spread for every bond every day. Only some bond-days trade, with
   bid-ask and heavy-tailed noise. Liquidity drives both and is never observed.
3. **Baseline.** Each past trade is divided by its rating's median spread at the
   time, so a stale trade moves with the market. The estimate is today's rating
   median times the weighted mean ratio. Weights favour the same bond and issuer,
   recent trades, similar tenor and larger size.
4. **Features.** `log_base`, `rating_id`, `sector_id`, `tenor`, `coupon`,
   `frequency`, `n_comps`, `effective_n`, `rel_dispersion`, `days_since_own`,
   `own_gap`, `level_gap`, `own_count_90d`.
5. **Model.** Three LightGBM models predict the 5%, 50% and 95% quantiles of the
   relative correction to the baseline. A smoothed pinball loss is used because
   LightGBM rejects monotone constraints with its built-in quantile loss.
6. **Calibration.** The score is how far a trade falls outside the raw range, in
   units of its width. Scores are grouped by staleness over a rolling window, and
   the target miss rate adapts after each day.
7. **Flags.** Absolute interval width and effective comparable count give
   `reliable`, `wide uncertainty` or `refer to human`.

Training (trading days 60-319), calibration (320-399) and testing (400-503) are
strictly time ordered. Today's trades reach the calibrator only after today's
valuations are made.

## Repository layout
| Path | Purpose |
|---|---|
| `src/pricing/` | Day counts, coupon schedules, zero curve, price and spread solver |
| `src/market/` | Synthetic market with hidden true spreads |
| `src/valuation/` | Baseline, features, quantile model, conformal calibration, pipeline |
| `src/evaluation/` | Error metrics, report tables, stress, latency, confidence intervals |
| `src/ui/` | HTML explorer and its template |
| `src/cli/` | `generate_data`, `score_baseline`, `evaluate_model`, `run_stress`, `build_ui`, `benchmark`, `time_docker` |
| `src/paths.py` | The output layout used by every command |
| `tests/` | Grouped like `src/` |

## Outputs
    outputs/seed_<seed>/
      data/       bonds, curve, trades, truth_eval_only
      baseline/   estimates and error tables
      model/      coverage and truth tables, latest valuations
      stress/     stress.csv
      ui/         valuations.html
      benchmark/  report.md and one CSV per table

`data/truth_eval_only.csv` is for evaluation only. Models must not read it.

## Results
| Metric (test period) | Seed 42 (default run) | Seeds 101-110, mean |
|---|---|---|
| Baseline MAE vs true spread (bps) | 20.1 | 22.0 |
| Model MAE vs true spread (bps) | 15.6 | 17.6 |
| Next-trade coverage, adaptive (target 90%) | 89.8% | 90.1% |
| True-spread coverage | 98.4% | 97.3% |

On seed 42, model MAE by flag was 10.7 bps (reliable), 21.5 (wide uncertainty)
and 47.9 (refer to human). Seeds 101-110 were not used during development.

## Performance and statistical validation
Measured with `python -m src.cli.benchmark` in Docker (Linux on WSL2, 4 logical
CPUs on an AMD laptop, Python 3.12.10, NumPy 2.1.3, pandas 2.2.3, LightGBM 4.5.0,
SciPy 1.14.1). Models run single threaded. Timings vary between machines and runs.

### Latency, single bond (2,000 calls each)
| Operation | p50 ms | p95 ms | p99 ms | per second |
|---|---|---|---|---|
| Price from spread | 0.044 | 0.090 | 0.132 | 19,568 |
| Spread from price | 0.436 | 0.670 | 0.798 | 2,125 |
| Stage 1: baseline and features | 1.5 | 2.3 | 2.7 | 621 |
| Stage 2: quantile model | 1.3 | 1.9 | 2.7 | 717 |
| Stage 3: conformal bounds | 0.8 | 1.3 | 1.5 | 1,110 |
| **End-to-end quote** | **5.5** | **8.5** | **10.5** | **163** |

An end-to-end quote is the point price plus the price range, with a fitted model.

### Throughput: batching
| Mode (500 bonds) | Seconds | Bonds per second |
|---|---|---|
| One bond per call | 3.0 | 165 |
| One batch | 0.45 | 1,101 (**6.7x**) |

Batching shares the model and calibration calls across bonds. This compares two
ways of calling the same code.

### Scaling the universe (baseline valuation)
| Bonds | Trades | Index build s | p50 ms | p99 ms | per second |
|---|---|---|---|---|---|
| 500 | 18,648 | 0.24 | 0.6 | 1.2 | 1,565 |
| 1,000 | 38,101 | 0.32 | 1.0 | 1.9 | 949 |
| 2,000 | 76,571 | 0.34 | 3.1 | 14.8 | 278 |
| 5,000 | 194,370 | 0.47 | 7.8 | 23.2 | 118 |

At 10x the bonds, median latency rises about 12x: each valuation scans every
trade in its lookback window. This covers the baseline stage only.

### Accuracy and coverage on 10 unseen seeds (101-110)
Each seed is an independently generated market with a full train, calibrate and
test run. Intervals are Student-t, 95%.

| Metric | Mean | 95% interval | Min | Max |
|---|---|---|---|---|
| Baseline MAE (bps) | 22.0 | 20.3 to 23.6 | 18.5 | 25.5 |
| Model MAE (bps) | 17.6 | 15.9 to 19.2 | 14.4 | 21.3 |
| MAE reduction (%) | **20.2** | 18.3 to 22.1 | 16.4 | 24.3 |
| Next-trade coverage (%) | **90.1** | 89.8 to 90.4 | 89.4 | 90.7 |
| True-spread coverage (%) | 97.3 | 96.8 to 97.8 | 96.3 | 98.0 |
| Median interval width (bps) | 67.5 | 65.1 to 69.8 | 62.1 | 72.3 |

The model beat the baseline on 10 of 10 seeds.

### Block bootstrap within seed 42
Valuations on nearby days are correlated, so blocks of about two weeks of test
days are resampled (2,000 resamples).

| Metric | Estimate | 95% interval |
|---|---|---|
| MAE improvement over baseline (bps) | 4.5 | 3.6 to 5.2 |
| Next-trade coverage (%) | 89.8 | 88.8 to 90.5 |

### Calibration curve (seed 42, model refitted per level)
| Nominal % | Raw quantiles % | Static conformal % | Adaptive conformal % | Adaptive width (bps) |
|---|---|---|---|---|
| 70 | 66.9 | 68.2 | 69.6 | 40.7 |
| 80 | 76.6 | 78.5 | 79.8 | 50.4 |
| 90 | 88.0 | 89.0 | 89.8 | 63.9 |
| 95 | 94.4 | 94.4 | 94.7 | 80.0 |

Adaptive coverage is within 0.4 points of nominal at all four levels.

### Dynamic workloads: stress on 3 unseen seeds (101-103)
Shock, noise and thinning start at day 450. Unseen issuers (10%, history hidden)
are scored from day 400. "First" is the first 10 trading days.

| Scenario | Period | Coverage mean % | Coverage worst % | Model MAE | Baseline MAE | Referred % |
|---|---|---|---|---|---|---|
| Normal | first | 90.6 | 89.6 | 14.4 | 17.9 | 7.3 |
| Normal | after | 90.5 | 90.0 | 16.0 | 20.7 | 8.2 |
| +200 bps shock | first | 47.0 | 45.6 | 137.3 | 143.6 | 56.9 |
| +200 bps shock | after | 99.9 | 99.9 | 30.6 | 40.1 | 97.5 |
| Extra noise | first | 72.8 | 71.7 | 15.3 | 18.2 | 9.8 |
| Extra noise | after | 86.2 | 85.5 | 18.5 | 21.2 | 30.1 |
| 70% fewer trades | first | 91.7 | 90.7 | 15.0 | 18.1 | 8.4 |
| 70% fewer trades | after | 90.5 | 90.1 | 18.5 | 22.2 | 10.5 |
| Unseen issuers | first | 90.2 | 80.0 | 20.2 | 24.7 | 6.6 |
| Unseen issuers | after | 91.0 | 90.3 | 14.5 | 18.9 | 5.5 |

## Design choices and constants
Constants are hand-set, not fitted to real market data.

| Constant | Value | Why |
|---|---|---|
| Universe | 500 bonds, 100 issuers, 504 weekdays | Two-year horizon |
| Rating spreads, AAA–B | 40, 65, 100, 170, 320, 520 bps | Credit ordering |
| Rating mix | 8, 17, 27, 28, 13, 7% | Mid-grade heavy |
| Zero curve | 6.4–7.2% | Upward sloping |
| Term factor | 0.7+0.25 ln(1+years) | Tenor effect |
| Liquidity L | Beta(1.2, 3) | Skewed to illiquid |
| Liquidity premium | 40(1−L)² bps | Illiquidity cost |
| AR(1) φ/σ: market, sector, issuer, curve | .99/.015, .985/.010, .98/.025, .995/4bps | Persistence |
| Daily trade probability | 0.005+0.6L² | Sparsity |
| Bid-ask offset | ±(3+15(1−L)) bps | Trade side |
| Trade noise | 4(3−2L) bps × t(4) | Fat tails |
| Trade size | Lognormal, median 5M, σ=1 | Skewed sizes |
| Baseline windows | level 20, lookback 180, half-life 20 days | Recency |
| Weights: bond, issuer, sector, rating, adjacent | 8, 3, 1, 0.4, 0.1 | Closeness |
| Tenor scale; size cap | 0.5 log-years; 2× | Damping |
| Split: train, calibrate, test | days 60–319, 320–399, 400–503 | No leakage |
| LightGBM | 300 rounds, 15 leaves, rate .05, min leaf 100 | Regularisation |
| Pinball smoothing, Hessian | 0.1, 0.25 | Stability |
| Conformal window, min group, γ | 80 days, 100, 0.01 | Adaptivity |
| Adaptive α bounds; width floor | 0.01–0.5; 1 bp | Safety |
| Staleness cuts | 5, 30 days | Grouping |
| Flag width percentiles | 80th, 95th | Triage |
| Refer if effective comparables | <3 | Evidence |
| Stress: shock, noise, retention | +200 bps, 20 bps × t(3), 30% | Severity |
| Stress onset; hidden issuers | day 450; 10% (from 400) | Unseen data |

| Choice | Reasoning | Cost |
|---|---|---|
| Synthetic data | The true spread is known, so error can be measured | Proves nothing about a real market |
| Baseline first, model corrects it | Explainable comparables; the model learns a smaller target | Baseline weights are untuned |
| Gradient boosting | Sparse tabular data; monotone constraints available | An earlier unconstrained scikit-learn model was more accurate (14.9 vs 15.6 bps, seed 42) |
| Conformal calibration | No distribution assumption; works on any quantile model | Weak under sudden regime change |
| Groups by staleness | Stale bonds need different widths | Small groups fall back to all scores (under 100) |
| Flag on absolute width | Relative width ranked errors the wrong way | Wide-spread ratings are flagged more |
| Single thread, fixed seeds | Reproducible results | Leaves cores unused |

## Invariants and tests
| Invariant | Test |
|---|---|
| No use of future trades | `test_features_have_no_lookahead`, `test_current_and_future_scores_are_ignored` |
| Hidden state never reaches the model | `test_hidden_state_never_reaches_the_model` |
| Price and spread round-trip; price falls as spread rises | `test_price_spread_round_trip`, `test_price_strictly_decreases_with_spread` |
| Invalid prices rejected | `test_unsolvable_price_rejected` |
| Point estimate stays inside its interval | `test_intervals_contain_the_point_estimate` |
| Monotone in rating and gap features | `test_monotone_in_constrained_features` |
| Deterministic training | `test_training_is_deterministic` |
| Confidence-interval calculations | `tests/evaluation/test_statistics.py` |

## Known weaknesses
- A +200 bps shock drops adaptive coverage to about 45% for the first 10 days,
  then intervals over-widen and almost every bond is referred.
- Extra noise: coverage is still below target after the first 10 days (86%).
- Unseen issuers: worst seed covered 80% in the first 10 days (75% on seed 42).
- On seed 42 the model did not beat the baseline for "refer to human" bonds (47.9 vs 47.1 bps).
- Intervals are conservative for the true spread because they include trading noise.
- Trades over-represent liquid bonds, and coverage is not guaranteed per rating.

## Assumptions and limits
- Data is synthetic; results do not prove real-market accuracy.
- Settlement equals trade date. No holiday calendar or business-day adjustment.
- Bullet bonds only, fixed coupons, short front stubs.
- Continuously compounded curve and flat spread; discount time is ACT/365F.
- Ratings are fixed over the simulation; no defaults.

## Scaling further
Not implemented. At larger scale: precompute daily rating medians, index trades
by issuer and sector to avoid window scans, batch valuations by date, keep
calibration scores in incrementally sorted windows and run dates in parallel
processes.
