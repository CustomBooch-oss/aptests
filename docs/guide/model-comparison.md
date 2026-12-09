# Model comparison

Two factor models can be compared by their cross-sectional R-squared. `rsquared_test` tests whether the population R-squared of two models are equal, using the Kan, Robotti and Shanken (2013) methodology.

```python
import numpy as np

import aptests as apt

rng = np.random.default_rng(0)
T, N = 600, 25
factors = 0.005 + 0.04 * rng.standard_normal((T, 3))
betas = rng.uniform(0.3, 1.5, (3, N))
portfolios = 0.002 * rng.standard_normal(N) + factors @ betas + 0.03 * rng.standard_normal((T, N))

print(apt.rsquared_test(portfolios, factors[:, :2], factors))  # nested: is the third factor's premium zero?
print(apt.rsquared_test(portfolios, factors[:, [0]], factors[:, [1]]))  # non-nested: same R-squared?
```

Each model is fitted by `fama_macbeth` with the same `weighting` ("ols" or "gls") and `intercept`. Its R-squared is \(\rho^2 = 1 - Q / Q_0\), where \(Q = e'We\) is the weighted sum of squared pricing errors and \(Q_0\) is the same for a model with only a constant. Models whose factors span the same space raise `ValueError`.

## Nested models

When every column of one factor set is a column of the other, the two population R-squared are equal exactly when the risk premia of the extra factors are zero. The test is the Wald test of those premia with the misspecification-robust covariance; chi-square with one degree of freedom per extra factor. The result's name is "Nested R-squared test".

## Non-nested models

For non-nested models the statistic is

\[ z = \frac{\hat\rho^2_1 - \hat\rho^2_2}{\mathrm{se}} \sim N(0, 1), \]

where the standard error comes from the influence functions of the two sample R-squared. The influence functions account for estimated betas, mean returns and, for GLS, the estimated weight matrix. Pass `lags` for Newey-West lags. The standard normal approximation holds under the null when at least one model is misspecified. Positive z means the first model has the higher R-squared. The result's name is "Non-nested R-squared test".

Limitation: if both models price the assets exactly, or the factors they do not share have zero premia in both, the non-nested statistic is not normal; Kan, Robotti and Shanken test those cases first. `aptests` does not run those pre-tests.

## What has been checked

- The non-nested standard error matches the leave-one-out jackknife (within 1% at T = 500 and 0.3% at T = 2000, OLS and GLS).
- In simulations the nested test rejected 4.5% to 5.8% of true nulls at the 5% level (T = 600 and 3000).
- The non-nested test rejected 5.6% to 6.4% with GLS; with OLS it over-rejected (11% at T = 600, 8% at T = 3000, 6% at T = 12000) in a design where the R-squared were very imprecisely estimated (12 assets): treat borderline OLS p-values with care.

## On real data

Kenneth French's 25 size/book-to-market portfolios, 1963-07 to 2023-12, `lags=3`:

- The first three five-factor columns against all five (nested): OLS chi2(2) = 5.96, p = 0.051; GLS 5.74, p = 0.057.
- FF3 against market plus momentum (non-nested): OLS z = 1.52, p = 0.13; GLS z = 1.46, p = 0.15.
- Sample OLS R-squared: FF3 0.63, market plus momentum 0.25. A large gap in sample R-squared is not significant with 25 portfolios.

Note: French's three-factor and five-factor files define SMB differently, so FF3 and FF5 from the two files are not nested; take nested subsets from one file.

!!! note "Factor models"
    The R-squared comes from `fama_macbeth`. See the [Fama-MacBeth guide](fama-macbeth.md) for fitting options.
