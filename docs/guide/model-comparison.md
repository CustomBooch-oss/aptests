# Model comparison

![Two models on a balance](../images/ideas/model-comparison.svg){ .idea }

Do two factor models explain the cross-section equally well? `rsquared_test` tests whether their population R-squared are equal, following Kan, Robotti and Shanken (2013).

```python
import numpy as np

import aptests as apt

rng = np.random.default_rng(0)
T, N = 600, 25
factors = 0.005 + 0.04 * rng.standard_normal((T, 3))
betas = rng.uniform(0.3, 1.5, (3, N))
portfolios = 0.002 * rng.standard_normal(N) + factors @ betas + 0.03 * rng.standard_normal((T, N))

print(apt.rsquared_test(portfolios, factors[:, :2], factors))  # nested: is the third's price of risk zero?
print(apt.rsquared_test(portfolios, factors[:, [0]], factors[:, [1]]))  # non-nested: same R-squared?
```

`fama_macbeth` fits each model with the same `weighting` ("ols" or "gls") and `intercept`. Models whose factors span the same space raise `ValueError`.

??? note "Details: how the R-squared is defined"
    The R-squared is \(\rho^2 = 1 - Q / Q_0\), where \(Q = e'We\) is the weighted sum of squared pricing errors.

    \(Q_0\) is the same sum for a model with only a constant (with `intercept=False`, with nothing).

## Nested models

Do the extra factors raise the R-squared? Models are nested when every column of one factor set is a column of the other. The result's name is "Nested R-squared test".

The two population R-squared are equal exactly when the extra factors have zero prices of covariance risk. The statistic is chi-square, with one degree of freedom per extra factor.

- The extra factors need nonzero betas on the test assets: check them with `beta_test`.
- With correlated factors, the `fama_macbeth` t-statistic of an extra factor's premium answers another question.

??? note "Details: prices of covariance risk and premia"
    The prices are \(\lambda = V_f^{-1}\gamma\), with \(\gamma\) the risk premia (Kan, Robotti and Shanken 2013). The test is the Wald test of those prices with the misspecification-robust covariance.

    A correlated factor can have a premium and add nothing to the R-squared, or add to the R-squared without a premium.

    Before 1.5.4 the test was of the premia.

## Non-nested models

For non-nested models, `rsquared_test` uses a z test. It refuses the comparison if neither set contains the other as identical columns but one set is spanned by the other. A positive z means the first model has the higher R-squared. The result's name is "Non-nested R-squared test".

\[ z = \frac{\hat\rho^2_1 - \hat\rho^2_2}{\mathrm{se}} \sim N(0, 1) \]

Pass `lags` for Newey-West lags.

!!! warning "When the statistic is not normal"
    The non-nested statistic is not normal if both models price the assets exactly, or if the factors they do not share have zero prices of covariance risk in both. Kan, Robotti and Shanken test those cases first. `aptests` does not run those pre-tests.

!!! warning "Too many false alarms with OLS"
    With `weighting="ols"`, the default, the non-nested test rejects equal R-squared too often. Do not rest a conclusion on a p-value a little below 0.05. Rejections at the 5% level with 12 assets ([validation](../validation/misspecification.md#non-nested-models)):

    | Periods | OLS | GLS |
    | :--- | :--- | :--- |
    | 60 | 10.3% | 1.2% |
    | 120 | 12.7% | 2.3% |
    | 240 | 12.2% | 3.6% |
    | 600 | 9.0% | 4.8% |
    | 1,200 | 7.0% | 5.1% |

??? note "Details: standard error"
    The standard error comes from the influence functions of the two sample R-squared. These account for estimated betas, mean returns and, for GLS, the estimated weight matrix.

    The standard normal approximation holds under the null when at least one model is misspecified.

## Comparing by Sharpe ratio: `sharpe_model_test`

Which set of traded factors attains the higher squared Sharpe ratio? Barillas, Kan, Robotti and Shanken (2020) compare \(\theta^2 = \mu'V^{-1}\mu\) between models.

`sharpe_model_test(factors1, factors2)` takes only the two factor sets, as excess returns. The test assets play no role. The non-nested z statistic is not normal when the models overlap and the factors they do not share add nothing to either model's attainable Sharpe ratio.

??? note "Details: nested and non-nested tests"
    **Nested models.** The Sharpe ratios are equal exactly when the extra factors have zero alpha on the smaller model's factors. The test is the robust Wald test of those alphas (with `lags`, Newey-West).

    `grs(extra, smaller)` is the exact version of that test under normal i.i.d. returns.

    **Non-nested models.** A z test with the influence function \(\phi_t = 2u_t - u_t^2 + \theta^2\), \(u_t = \mu'V^{-1}(f_t - \mu)\). With small Sharpe ratios and a few hundred periods it is conservative.

## Comparing by HJ distance: `hj_distance_test`

Which of two linear SDFs is closer to pricing the same test assets? `hj_distance_test` compares their Hansen-Jagannathan distances (Kan and Robotti 2009).

Pass gross returns, or payoffs with `prices`. A positive statistic means the first model has the larger distance.

As with the R-squared test, the non-nested z test is not normal when the models overlap and the unshared factors add nothing in either model.

??? note "Details: nested and non-nested tests"
    **Nested models.** The Wald test that the extra factors' SDF coefficients are zero, with their misspecification-robust covariance (`HJResult.cov`, see [the HJ distance guide](hj-distance.md)).

    **Non-nested models.** A z test with the influence function of \(\hat\delta^2\). Because \(\hat\lambda\) minimises the distance, its estimation error drops out.

## Several models side by side: `compare_models`

How do several models fare on the same test assets and periods? `compare_models` takes the models by name:

```python
import numpy as np

import aptests as apt

rng = np.random.default_rng(0)
f = 0.005 + 0.04 * rng.standard_normal((600, 3))
portfolios = f @ rng.uniform(0.3, 1.5, (3, 25)) + 0.03 * rng.standard_normal((600, 25))

models = {"CAPM": f[:, :1], "two factors": f[:, :2], "three factors": f}
result = apt.compare_models(portfolios, models, risk_free=np.full(600, 0.002))
print(result)
result.grs["CAPM"]  # every model's results are kept; result.to_frame() gives the table
```

With `dropna=True` a period missing in one model is dropped for all, so that the statistics are comparable.

- The table describes the sample. Adding a factor never lowers the Sharpe ratio or the R-squared, so a larger model looks better whether or not it is.
- Use the tests above to judge whether a difference between two models is more than noise.

??? note "Details: the columns"
    - GRS statistic and p-value.
    - Fama and French (2015) alpha statistics.
    - Average time-series R-squared.
    - Highest Sharpe ratio the factors attain.
    - Cross-sectional R-squared.
    - HJ distance, with `risk_free`.

## Out of sample: `out_of_sample` and `model_confidence_set`

![A line fitted on the first periods and judged on the later ones](../images/ideas/out-of-sample.svg){ .idea }

In-sample statistics favour the larger model. `out_of_sample` re-estimates each model on past periods and judges it on the next period, which the model has not seen.

```python
oos = apt.out_of_sample(portfolios, models, window=240)
print(oos)
oos.predictive_rsquared  # how well beta times the factor means predicts the next period's returns
oos.sharpe_ratios  # the out-of-sample Sharpe ratio of each model's tangency portfolio
```

The window is rolling, or expanding with `expanding=True`. The factors must be traded, because the premia are their means.

??? note "Details: measures and window"
    - Sharpe ratio of the tangency portfolio (Kozak, Nagel and Santosh 2020; Lettau and Pelger 2020).
    - Root mean square of the out-of-sample alphas (Lettau and Pelger 2020).
    - Total and predictive R-squared of Kelly, Pruitt and Su (2019): the shares of the test assets' squared returns that \(\hat\beta' f_t\) and \(\hat\beta'\hat\lambda\) explain.

    `window` defaults to half the periods, or to the shortest window the largest model allows if that is longer.

![A set of models, with the worst ones removed from it](../images/ideas/model-confidence-set.svg){ .idea }

Which models are best, allowing for noise? The model confidence set of Hansen, Lunde and Nason (2011) keeps the models whose losses are not significantly worse than the best's.

```python
mcs = oos.model_confidence_set(rng=0)  # the per-period losses in oos.losses, with the models' names
print(mcs)
mcs.included  # the models in the 95% set
```

`apt.model_confidence_set` takes any losses, one column per model, lower being better, such as squared forecast errors.

!!! warning "Autocorrelated losses"
    With autocorrelated losses, a model as good as the best is dropped more often than the level allows. Read a borderline exclusion with care.

??? note "Details: methods and size"
    `method="range"` (the default) compares every pair of models, `"max"` each model with the average.

    Standard errors come from a circular block bootstrap with blocks chosen from the losses (`lags="auto"`). It gives the same p-values as the arch package given the same draws.

    With autocorrelated losses and `confidence_level=0.9`, the validation simulations dropped such a model 10% to 15% of the time (arch's MCS too).

## What has been checked

The non-nested R-squared, Sharpe and HJ standard errors were close to the leave-one-out jackknife estimates in the checks below. The non-nested R-squared test over-rejected with OLS in one design: treat borderline OLS p-values with care.

??? note "Details: R-squared tests"
    The non-nested standard error is within 1% of the jackknife at T = 500 and 0.3% at T = 2000, OLS and GLS.

    Rejections of true nulls at the 5% level:

    - Nested test: 4.5% to 5.8% (T = 600 and 3000).
    - Non-nested test with GLS: 5.6% to 6.4%.
    - Non-nested test with OLS: 11% at T = 600, 8% at T = 3000, 6% at T = 12000. In this design the R-squared were very imprecisely estimated (12 assets).

??? note "Details: Sharpe and HJ tests"
    The non-nested standard errors of `sharpe_model_test` and `hj_distance_test` match the jackknife within 0.5% (T = 1500). The nested Sharpe test equals statsmodels' HC0 and HAC Wald tests of the extra factor's alpha to 1e-12.

    Symmetric simulations with equal population values, rejections of true nulls at the 5% level:

    - Non-nested Sharpe and HJ tests: 5.5% and 4.5% with T = 3000.
    - The same two tests: 2.5% and 3.0% at T = 600 with monthly Sharpe ratios of 0.125.
    - Nested HJ test: 4.2% to 4.5%.

## On real data

On Kenneth French's 25 size/book-to-market portfolios, a large gap in sample R-squared was not significant: FF3 0.63 against market plus momentum 0.25.

??? note "Details: results, 1963-07 to 2023-12, `lags=3`"
    The nested comparisons set the first three five-factor columns against all five. The non-nested ones set FF3 against market plus momentum.

    **R-squared, nested.** OLS chi2(2) = 3.92, p = 0.15; GLS 2.98, p = 0.23. The test before 1.5.4, of the premia instead of the prices of covariance risk, gave 5.96 and p = 0.051 with OLS.

    **R-squared, non-nested.** OLS z = 1.52, p = 0.13; GLS z = 1.46, p = 0.15. Sample OLS R-squared: FF3 0.63, market plus momentum 0.25, with 25 portfolios.

    **Maximum Sharpe ratio.** Nested: chi2(2) = 31.6, p = 4e-7, so RMW and CMA raise the attainable Sharpe ratio. Non-nested: z = -0.50, p = 0.62.

    **HJ distance** on the 25 portfolios (gross returns). Nested: chi2(2) = 2.88, p = 0.24. Non-nested: z = -1.42, p = 0.16.

Models count as nested when the columns of one are identical columns of the other. The tests refuse factors that are only combinations of the other model's, or the same factors in other units.

??? note "Details: why the tests refuse"
    The z test is not valid for nested models.

French's three-factor and five-factor files define SMB differently, so FF3 and FF5 from the two files are not nested. Take nested subsets from one file.

!!! note "Factor models"
    The R-squared comes from `fama_macbeth`. See the [Fama-MacBeth guide](fama-macbeth.md) for fitting options.
