# Changelog

## Unreleased

- `beta_test`: per-factor test that all betas are zero (useless factor), exact F by default or robust Wald with `robust=True`.
- `rank_test`: Kleibergen-Paap test that `[1, B]` (or `B`) has reduced rank, so the risk premia are not identified.
- `premia_test` and `premia_confidence_set`: Anderson-Rubin-type test of the risk premia (Kleibergen 2009), valid for weak and useless factors; the confidence set inverts it for one factor.
- `sharpe_ratio` (delta-method standard errors and confidence intervals, Lo 2002) and `sharpe_test` (Ledoit-Wolf 2008 test that two Sharpe ratios are equal), both with optional Newey-West `lags`.
- `adjust_pvalues`: Bonferroni, Holm, Benjamini-Hochberg and Benjamini-Yekutieli adjustments for testing many factors or strategies.
- `evaluate`: runs the alpha tests, the identification tests, Fama-MacBeth and (given `risk_free`) the HJ distance, and reports them in one `summary()`; a test that cannot run on the data is reported with the reason.
- Bootstrap p-values (`bootstrap=` draws, `seed=`): wild bootstrap for `beta_test(robust=True)` and `rank_test`, block bootstrap for `hj_distance`.
- Column names of pandas and Polars inputs (and named Series) are carried into the results; `summary()` on `TwoPassResult`, `HJResult`, `BayesAlphaResult` and `SharpeResult`; `TwoPassResult.to_frame()` returns a pandas DataFrame; `str(TestResult)` is one readable line.
- `dropna=True` on every test drops periods with missing values instead of raising.
- Docs: guides to useless factors and identification, Sharpe ratios, and multiple testing; a tutorial on testing a new factor; the Fama-French example reports the identification tests.

## 0.2.0 (2026-12-09)

- Documentation site at https://custombooch-oss.github.io/aptests/: getting started, choosing a test, a guide per method, the Fama-French example, validation and the API reference. Its code examples run in the test suite.
- `bayes_alpha_test`: Barillas and Shanken (2018) Bayesian test of zero alphas (Bayes factor, posterior probability, approximate null via `k0`), which also compares nested models. Their many-model posterior probabilities are left out (Chib, Zeng and Zhao 2020).

## 0.1.1 (2026-12-08)

- `examples/fama_french_25.py`: GRS, Pesaran-Yamagata, Fama-MacBeth and the HJ distance for the Fama-French three-factor model on the 25 size/book-to-market portfolios (downloads the data when run).
- `CITATION.cff`, so GitHub and Zenodo can produce a citation.

## 0.1.0 (2026-12-08)

First release.

- Alpha and spanning tests: `grs`, `kan_zhou_f1`, `kan_zhou_f2`, `step_down`, `huberman_kandel`, `kempf_memmel`, `pesaran_yamagata`.
- Two-pass cross-sectional regressions: `fama_macbeth`, with OLS or GLS weights and Fama-MacBeth, Shanken, robust and misspecification-robust covariances.
- Hansen-Jagannathan distance with the Jagannathan-Wang test (`hj_distance`), and `weighted_chi2_sf` (Imhof).
