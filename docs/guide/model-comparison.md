# Model comparison

![Two models on a balance](../images/ideas/model-comparison.svg){ .idea }

Two factor models can be compared by their cross-sectional R-squared. `rsquared_test` tests whether the population R-squared of two models are equal, using the Kan, Robotti and Shanken (2013) methodology.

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

Each model is fitted by `fama_macbeth` with the same `weighting` ("ols" or "gls") and `intercept`. Its R-squared is \(\rho^2 = 1 - Q / Q_0\), where \(Q = e'We\) is the weighted sum of squared pricing errors and \(Q_0\) is the same for a model with only a constant (with `intercept=False`, with nothing). Models whose factors span the same space raise `ValueError`.

## Nested models

When every column of one factor set is a column of the other, the two population R-squared are equal exactly when the extra factors have zero prices of covariance risk, \(\lambda = V_f^{-1}\gamma\) with \(\gamma\) the risk premia (Kan, Robotti and Shanken 2013). The test is the Wald test of those prices with the misspecification-robust covariance; chi-square with one degree of freedom per extra factor. Like every such t- or Wald test it needs extra factors with betas: check them with `beta_test`. The t-statistic of an extra factor's premium in `fama_macbeth` answers another question when the factors are correlated: such a factor can have a premium and add nothing to the R-squared, or add to it without a premium. (Before 1.5.4 the test was of the premia.) The result's name is "Nested R-squared test".

## Non-nested models

For non-nested models the statistic is

\[ z = \frac{\hat\rho^2_1 - \hat\rho^2_2}{\mathrm{se}} \sim N(0, 1), \]

where the standard error comes from the influence functions of the two sample R-squared. The influence functions account for estimated betas, mean returns and, for GLS, the estimated weight matrix. Pass `lags` for Newey-West lags. The standard normal approximation holds under the null when at least one model is misspecified. Positive z means the first model has the higher R-squared. The result's name is "Non-nested R-squared test".

Limitation: if both models price the assets exactly, or the factors they do not share have zero prices of covariance risk in both, the non-nested statistic is not normal; Kan, Robotti and Shanken test those cases first. `aptests` does not run those pre-tests.

## Comparing by Sharpe ratio: `sharpe_model_test`

For models of traded factors, Barillas, Kan, Robotti and Shanken (2020) compare the highest squared Sharpe ratio each model's factors attain, \(\theta^2 = \mu'V^{-1}\mu\). The test assets play no role, so `sharpe_model_test(factors1, factors2)` takes only the two factor sets (excess returns).

- Nested models: the Sharpe ratios are equal exactly when the extra factors have zero alpha on the smaller model's factors. The test is the robust Wald test of those alphas (with `lags`, Newey-West); `grs(extra, smaller)` is its exact version under normal i.i.d. returns.
- Non-nested models: a z test with the influence function \(\phi_t = 2u_t - u_t^2 + \theta^2\), \(u_t = \mu'V^{-1}(f_t - \mu)\). With small Sharpe ratios and a few hundred periods it is conservative.

## Comparing by HJ distance: `hj_distance_test`

Kan and Robotti (2009) compare two linear SDFs by their Hansen-Jagannathan distances on the same test assets (gross returns, or payoffs with `prices`). A positive statistic means the first model has the larger distance.

- Nested models: the Wald test that the extra factors' SDF coefficients are zero, with their misspecification-robust covariance (`HJResult.cov`, see [the HJ distance guide](hj-distance.md)).
- Non-nested models: a z test with the influence function of \(\hat\delta^2\); because \(\hat\lambda\) minimises the distance, its estimation error drops out.

The same limitation as for the R-squared test applies to both: the non-nested z test is not normal when the models overlap and the factors they do not share add nothing in either model.

## Several models side by side: `compare_models`

`compare_models` takes the models by name and evaluates each on the same test assets and periods:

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

The columns are the GRS statistic and p-value, the Fama and French (2015) alpha statistics, the average time-series R-squared, the highest Sharpe ratio the factors attain, the cross-sectional R-squared and, with `risk_free`, the HJ distance. With `dropna=True` a period missing in one model is dropped for all, so that the statistics are comparable.

The table describes the sample. Adding a factor never lowers the Sharpe ratio or the R-squared, so a larger model looks better whether or not it is. The tests above say whether a difference between two models is more than noise.

## Out of sample: `out_of_sample` and `model_confidence_set`

![A line fitted on the first periods and judged on the later ones](../images/ideas/out-of-sample.svg){ .idea }

In-sample statistics favour the larger model. `out_of_sample` re-estimates each model on a rolling window of past periods (or an expanding one, `expanding=True`) and judges it on the next period, which it has not seen:

```python
oos = apt.out_of_sample(portfolios, models, window=240)
print(oos)
oos.predictive_rsquared  # how well beta times the factor means predicts the next period's returns
oos.sharpe_ratios  # the out-of-sample Sharpe ratio of each model's tangency portfolio
```

The measures are the tangency portfolio's Sharpe ratio (Kozak, Nagel and Santosh 2020; Lettau and Pelger 2020), the root mean square of the out-of-sample alphas (Lettau and Pelger 2020), and the total and predictive R-squared of Kelly, Pruitt and Su (2019): the shares of the test assets' squared returns that \(\hat\beta' f_t\) and \(\hat\beta'\hat\lambda\) explain. The factors must be traded, because the premia are their means. `window` defaults to half the periods, or to the shortest window the largest model allows if that is longer.

![A set of models, with the worst ones removed from it](../images/ideas/model-confidence-set.svg){ .idea }

Which models are best, allowing for noise? The model confidence set of Hansen, Lunde and Nason (2011) keeps the models whose losses are not significantly worse than the best's:

```python
mcs = oos.model_confidence_set(rng=0)  # the per-period losses in oos.losses, with the models' names
print(mcs)
mcs.included  # the models in the 95% set
```

`apt.model_confidence_set` takes any losses, one column per model, lower being better, such as squared forecast errors. `method="range"` (the default) compares every pair of models, `"max"` each model with the average. Standard errors come from a circular block bootstrap with blocks chosen from the losses (`lags="auto"`). It gives the same p-values as the arch package given the same draws. With autocorrelated losses it drops a model as good as the best more often than the level allows (10% to 15% of the time with `confidence_level=0.9` in the validation simulations; arch's MCS too), so read a borderline exclusion with care.

## What has been checked

- The non-nested standard error matches the leave-one-out jackknife (within 1% at T = 500 and 0.3% at T = 2000, OLS and GLS).
- In simulations the nested test rejected 4.5% to 5.8% of true nulls at the 5% level (T = 600 and 3000).
- The non-nested test rejected 5.6% to 6.4% with GLS; with OLS it over-rejected (11% at T = 600, 8% at T = 3000, 6% at T = 12000) in a design where the R-squared were very imprecisely estimated (12 assets): treat borderline OLS p-values with care.

- The non-nested standard errors of `sharpe_model_test` and `hj_distance_test` match the jackknife within 0.5% (T = 1500). The nested Sharpe test equals statsmodels' HC0 and HAC Wald tests of the extra factor's alpha to 1e-12.
- In symmetric simulations with equal population values, the non-nested Sharpe and HJ tests rejected 5.5% and 4.5% of true nulls at the 5% level with T = 3000 (2.5% and 3.0% at T = 600 with monthly Sharpe ratios of 0.125); the nested HJ test 4.2% to 4.5%.

## On real data

Kenneth French's 25 size/book-to-market portfolios, 1963-07 to 2023-12, `lags=3`:

- The first three five-factor columns against all five (nested): OLS chi2(2) = 3.92, p = 0.15; GLS 2.98, p = 0.23. (The test before 1.5.4, of the premia instead of the prices of covariance risk, gave 5.96 and p = 0.051 with OLS.)
- FF3 against market plus momentum (non-nested): OLS z = 1.52, p = 0.13; GLS z = 1.46, p = 0.15.
- Sample OLS R-squared: FF3 0.63, market plus momentum 0.25. A large gap in sample R-squared is not significant with 25 portfolios.
- Maximum Sharpe ratio, first three five-factor columns against all five (nested): chi2(2) = 31.6, p = 4e-7, so RMW and CMA raise the attainable Sharpe ratio. FF3 against market plus momentum: z = -0.50, p = 0.62.
- HJ distance on the 25 portfolios (gross returns): first three five-factor columns against all five, chi2(2) = 2.88, p = 0.24; FF3 against market plus momentum, z = -1.42, p = 0.16.

Models are recognised as nested when the columns of one are identical columns of the other. If one model's factors are only combinations of the other's, or the same factors in other units, the tests refuse, because the z test is not valid for nested models.

Note: French's three-factor and five-factor files define SMB differently, so FF3 and FF5 from the two files are not nested; take nested subsets from one file.

!!! note "Factor models"
    The R-squared comes from `fama_macbeth`. See the [Fama-MacBeth guide](fama-macbeth.md) for fitting options.
