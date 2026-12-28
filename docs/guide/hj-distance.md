# Hansen-Jagannathan distance

A stochastic discount factor (SDF) \(m_t\) prices assets if \(E[R_t m_t] = q\), where \(q\) are the prices (1 for gross returns). `hj_distance` takes a linear SDF in the factors,

\[ m_t = \lambda_0 + \lambda_1' f_t, \]

and finds the \(\lambda\) that minimises the pricing errors \(g(\lambda) = E[R m] - q\), weighted by the inverse second-moment matrix of returns \(G = E[RR']\):

\[ \delta^2 = \min_\lambda\ g(\lambda)' G^{-1} g(\lambda). \]

\(\delta\) is the largest pricing error the SDF makes on any portfolio of the assets with unit second moment. Because the weighting matrix does not depend on the model, \(\delta\) can compare models with different factors on the same assets.

```python
import numpy as np
import aptests as apt

rng = np.random.default_rng(4)
T = 600
factors = 0.006 + 0.045 * rng.standard_normal((T, 2))
gross = 1.0 + factors @ rng.uniform(0.5, 1.5, (2, 10)) + 0.02 * rng.standard_normal((T, 10))

res = apt.hj_distance(gross, factors)
print(res.distance)  # delta
print(res.params)  # SDF coefficients [lambda_0, lambda_1...]
print(res.test.pvalue)  # Jagannathan-Wang test of delta = 0
```

**Use gross returns** (1 + r) with the default prices of 1. From excess returns, pass 1 + r + the risk-free rate. For other payoffs, such as managed portfolios, pass their `prices`, which must not all be zero.

## Standard errors of the SDF coefficients

`res.params` holds \(\hat\lambda\); `res.std_errors(kind)`, `res.tstats(kind)`, `res.pvalues(kind)` and `res.conf_int(kind)` give inference with `kind = "misspecification_robust"` (the default, valid when the SDF does not price the assets exactly, Kan and Robotti 2009; Gospodinov, Kan and Robotti 2014) or `"robust"` (correctly specified SDF). Both are robust to heteroskedasticity and, with `lags`, autocorrelation. The misspecification-robust errors match the leave-one-out jackknife within 0.3% at T = 2000; in three samples of a misspecified model the `"robust"` errors were 2% to 17% too small.

## Choosing the factors: `hj_factor_selection`

A useless factor does more damage in the SDF than in a regression. Gospodinov, Kan and Robotti (2014) show that in a misspecified model the `"robust"` t-statistic of a useless factor's coefficient rejects far too often, so the factor looks as if it improves the model, and that the factor also distorts the estimates and t-statistics of the other coefficients. The misspecification-robust t-statistic stays valid (conservative when a useless factor is present), so they select factors with it, one at a time:

```python
res = apt.hj_factor_selection(gross, factors)
print(res.summary())  # factors kept, factors dropped in order
res.to_frame()  # each factor's last t-statistic and the step at which it was dropped
```

The procedure fits `hj_distance` with all K factors, drops the factor with the smallest \(|t|\) among those not significant at the Bonferroni level \((1 - \text{confidence\_level})/K\), refits, and stops when every remaining factor is significant or none is left. The constant always stays. `res.steps` holds each model's t-statistics, and `res.hj_distance` the final model (`None` if every factor was dropped). Dropping one factor at a time keeps useful factors when only a combination of them is useless.

Why the misspecification-robust t-statistics matter: in 10,000 simulations like Gospodinov, Kan and Robotti's Table 4 (gross returns on 25 assets, two priced factors, one factor correlated with the returns but unpriced and one useless factor), with a misspecified model the procedure kept the useless factor 0.9% to 1.3% of the time at T = 200, 600 and 1000, while the same procedure with the usual robust t-statistics kept it 20%, 40% and 52% of the time, more often as T grows. When the model is correctly specified the usual t-statistics kept it about 1% of the time and the misspecification-robust ones 0.1%. The priced factors survived more often as T grew (with misspecification, 64% and 16% at T = 600, 83% and 28% at T = 1000).

## The specification test

Under the null \(\delta = 0\), \(T\hat\delta^2\) converges to a weighted sum of \(N - K - 1\) independent \(\chi^2_1\) variables (Jagannathan and Wang 1996), not to a \(\chi^2\). The weights are in `res.weights`. This limit needs a long sample, so by default the p-value comes from 999 bootstrap samples; `bootstrap=0` gives the limit, by Imhof's (1961) exact inversion, also available as `weighted_chi2_sf`.

- `lags` sets Newey-West lags for the covariance of the pricing errors.
- With `bootstrap=0` the test over-rejects in small samples, a known property of the asymptotic distribution, and badly when \(N\) is not small relative to \(T\): with 25 test assets priced exactly by one factor it rejected 25% of the time at the 5% level with \(T = 120\), 13% with \(T = 240\) and 7.5% with \(T = 600\) (`gmm_many_assets_size`). With \(N = 8\) and \(T = 3000\) its size is 5.1%.
- The bootstrap (`rng` makes the result repeatable) works as follows: the periods are resampled (in blocks of `lags + 1`) and the pricing errors recentred so that the model holds in every resample (Hall and Horowitz 1996). In simulations with \(T = 300\) it rejected a correct SDF 4.5% of the time at the 5% level, against 6.0% for the asymptotic test, and had about the same power against a wrong one. With 25 assets it is cautious: 1.9% with \(T = 120\), 3.9% with \(T = 240\) and 4.3% with \(T = 600\). A resample holds about 63% of the periods, so with N above roughly half of T the bootstrap stops with an error; there the limit rejects nearly every true model, so use fewer assets.

It needs more assets than SDF parameters: \(N > K + 1\).
