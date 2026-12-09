# How it is validated

Every method is checked against something outside aptests itself. Fast versions of these checks run in `tests/` on every commit. The full-size simulations that produced the figures below are in [`scripts/validation.py`](https://github.com/CustomBooch-oss/aptests/blob/main/scripts/validation.py).

- **R reference.** `grs` and `pesaran_yamagata` match the CRAN package spantest 1.1.3 to about `1e-12` on five datasets (`scripts/spantest_reference.R` regenerates the values; no spantest code is used).
- **Exact null distributions.** With i.i.d. normal residuals and `T = 20`, the p-values of `kan_zhou_f1`, `kan_zhou_f2`, `huberman_kandel` and `kempf_memmel` are uniform under the null (Kolmogorov-Smirnov), as exact F tests must be.
- **Identities.** `kan_zhou_f1` equals `grs`. `huberman_kandel` equals the product of the two step-down likelihood ratios. `kempf_memmel` equals the F test on the global minimum-variance weights from Kempf and Memmel's single regression.
- **Two-pass errors.** The point estimates equal linearmodels' `LinearFactorModel`. Its GMM standard errors equal `misspecification_robust` up to its `T / (T - K - 1)` degrees-of-freedom factor. The misspecification-robust variance matches the leave-one-out jackknife variance, and the gap closes at rate `1/T`: 2.0% at T=500, 0.5% at 2000 and 0.17% at 6000 for GLS.
- **Bayesian alpha test.** `bayes_alpha_test` reproduces Barillas and Shanken's CAPM-versus-FF3 example (Bayes factor 0.13, posterior 11.6%). For one asset its closed form matches numerical integration of the stated priors to `1e-6`.
- **Useless factors and identification.** For one asset, `beta_test` equals the squared OLS t-statistic and its robust version equals statsmodels' HC0 and HAC Wald statistics. The exact F test has uniform p-values under the null. `rank_test` with one factor equals the robust beta test, is unchanged by rescaling or combining factors and (with `intercept=True`) by which asset comes last, and in simulations rejects identified models and accepts useless and level factors. Its robust version over-rejects with many assets (about 10% to 17% at the 5% level with N = 25, T = 720).
- **HJ distance.** The distance matches direct numerical minimisation. The Imhof p-values match the exact chi-square and simulated weighted sums. The Jagannathan-Wang test's size is 5.2% at the 5% level at `T = 3000`; it over-rejects slightly in small samples, as reported in the literature.

## Differences from spantest

spantest's `span_f1` does not equal its own `span_grs`, although the two statistics are algebraically identical. Its `span_f2` and `span_hk` differ from the exact Wilks-lambda forms here by 0.003% to 2%. Its `span_km` fails to reject on data where adding the test assets cuts the minimum-variance portfolio's variance by 75%. aptests follows Kan and Zhou (2012) and Kempf and Memmel (2006), and the exact-size simulations above check those forms.
