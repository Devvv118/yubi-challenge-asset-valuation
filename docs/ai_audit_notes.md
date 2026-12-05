# AI assistance audit notes (input for SUBMISSION.md section 8)

Tool: Claude (Anthropic), used for design, code and tests.

| Flaw in AI output | How it was found | Fix |
|---|---|---|
| Spread solver accepted a clean price of 0: adding accrued interest made the target solvable | Test `test_unsolvable_price_rejected[0.0]` failed | Reject non-positive and NaN clean prices |
| Plan assumed LightGBM supports monotone constraints with its quantile objective | Checked the LightGBM 4.5.0 source (`gbdt.cpp`) | Custom smoothed pinball objective |
| Confidence flag used width / spread, so "reliable" bonds had larger errors than flagged ones | `truth_flag` table on seed 42 | Flag on absolute width; ordering checked on seeds 42 and 7 |

Note: the flag fix was prompted by seed 42 test results, so seed 7 is the cleaner check.
The first scikit-learn model had lower error on seed 42 (14.9 bps) than the
constrained LightGBM model (15.6 bps).
