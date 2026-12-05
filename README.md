# Problem 2: Illiquid Asset Valuation & Uncertainty Calibration

## Run
    make run      # build the Docker image and run the full pipeline
    make docker-test   # tests inside Docker
    make test     # tests only (local)
    make local    # data, baseline and model stages (local)
    make stress   # shock, noise, thin trading, unseen issuers
    make ui       # HTML valuation explorer

Add `SEED=7` to any local stage to use another seed. Without `make`, run the
module directly, for example `python -m src.cli.evaluate_model --seed 7`.

## Requirements
Docker is enough for `make run`; no local Python is needed. Without `make`:

    docker build --provenance=false -t yubi-challenge .
    docker run --rm yubi-challenge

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

## Repository layout
| Path | Purpose |
|---|---|
| `src/pricing/` | Day counts, coupon schedules, zero curve, price and spread solver |
| `src/market/` | Synthetic market with hidden true spreads |
| `src/valuation/` | Comparable-bond baseline, features, monotone quantile LightGBM, conformal calibration, pipeline |
| `src/evaluation/` | Error metrics, report tables, stress scenarios |
| `src/ui/` | HTML explorer and its template |
| `src/cli/` | Commands: `generate_data`, `score_baseline`, `evaluate_model`, `run_stress`, `build_ui` |
| `src/paths.py` | The output layout used by every command |
| `tests/` | Grouped like `src/` |

## Outputs
    outputs/seed_<seed>/
      data/      bonds, curve, trades, truth_eval_only
      baseline/  estimates and error tables
      model/     coverage and truth tables, latest valuations
      stress/    stress.csv
      ui/        valuations.html

`data/truth_eval_only.csv` is for evaluation only. Models must not read it.
Baseline weights are hand-chosen and have not been tuned.

The 90% interval targets the next traded spread. Coverage is empirical: it is
not guaranteed under regime shifts or for each rating separately. Trades
over-represent liquid bonds.

## Results (synthetic data)
| Metric (test period) | Seed 42 | Seed 7 |
|---|---|---|
| Baseline MAE vs true spread (bps) | 20.1 | 16.6 |
| Model MAE vs true spread (bps) | 15.6 | 13.5 |
| Next-trade coverage, adaptive (target 90%) | 89.8% | 89.7% |
| True-spread coverage | 98.4% | 98.7% |
| Model MAE: reliable / wide / refer (bps) | 10.7 / 21.5 / 47.9 | 9.9 / 21.2 / 33.5 |
| Model evaluation runtime, local, without tests (s) | 23.9 | 26.0 |

Stress results are in `SUBMISSION.md` section 6.

Known weaknesses:
- A +200 bps shock drops adaptive coverage to 44% for the first 10 days.
- AAA next-trade coverage was 78.9% on seed 7 (341 trades), against 88.0% on seed 42.
- On seed 42 the model did not beat the baseline for "refer to human" bonds (47.9 vs 47.1 bps).
- Intervals are conservative for the true spread because they include trading noise.

## Assumptions and limits
- Data is synthetic; results do not prove real-market accuracy.
- Settlement equals trade date. No holiday calendar or business-day adjustment.
- Bullet bonds only, fixed coupons, short front stubs.
- Continuously compounded curve and flat spread; discount time is ACT/365F.
- Ratings are fixed over the simulation; no defaults.

