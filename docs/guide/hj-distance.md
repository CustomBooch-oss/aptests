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

**Use gross returns** (1 + r) with the default prices of 1. To price excess returns or other payoffs, pass `prices`.

## Standard errors of the SDF coefficients

`res.params` holds \(\hat\lambda\); `res.std_errors(kind)`, `res.tstats(kind)`, `res.pvalues(kind)` and `res.conf_int(kind)` give inference with `kind = "misspecification_robust"` (the default, valid when the SDF does not price the assets exactly, Kan and Robotti 2009; Gospodinov, Kan and Robotti 2014) or `"robust"` (correctly specified SDF). Both are robust to heteroskedasticity and, with `lags`, autocorrelation. The misspecification-robust errors match the leave-one-out jackknife within 0.3% at T = 2000; on a misspecified model the `"robust"` errors were 8% to 29% too small.

## The specification test

Under the null \(\delta = 0\), \(T\hat\delta^2\) converges to a weighted sum of \(N - K - 1\) independent \(\chi^2_1\) variables (Jagannathan and Wang 1996), not to a \(\chi^2\). The weights are in `res.weights`, and the p-value comes from Imhof's (1961) exact inversion, also available as `weighted_chi2_sf`.

- `lags` sets Newey-West lags for the covariance of the pricing errors.
- The test over-rejects somewhat in small samples, a known property of the asymptotic distribution. With \(T = 3000\) its size is 5.2% at the 5% level.
- `bootstrap=999` (with a `seed`) replaces the p-value with a bootstrap one: the periods are resampled (in blocks of `lags + 1`) and the pricing errors recentred so that the model holds in every resample (Hall and Horowitz 1996). In simulations with \(T = 300\) it rejected a correct SDF 3.6% of the time at the 5% level, against 5.6% for the asymptotic test, with the same power against a wrong one.

It needs more assets than SDF parameters: \(N > K + 1\).
