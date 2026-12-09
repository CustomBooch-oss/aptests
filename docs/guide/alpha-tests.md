# Alpha tests

An alpha test asks whether a factor model prices a set of test assets. Each test asset's excess return is regressed on the factors,

\[ r_{it} = \alpha_i + \beta_i' f_t + \varepsilon_{it}, \]

and the null is that all \(\alpha_i = 0\). With traded factors (excess returns of portfolios), zero alphas mean the factors span the tangency portfolio of factors plus test assets.

## GRS

The Gibbons, Ross and Shanken (1989) test is the standard choice:

\[ \text{GRS} = \frac{T - N - K}{N}\,\frac{\hat\alpha' \hat\Sigma^{-1} \hat\alpha}{1 + \hat\mu' \hat\Omega^{-1} \hat\mu} \sim F(N,\ T - N - K), \]

where \(\hat\Sigma\) is the residual covariance, and \(\hat\mu\), \(\hat\Omega\) are the factor means and covariance (all maximum-likelihood, dividing by \(T\)).

```python
import numpy as np
import aptests as apt

rng = np.random.default_rng(0)
T = 240
factors = 0.005 + 0.04 * rng.standard_normal((T, 3))
betas = rng.uniform(0.5, 1.5, (3, 10))
priced = factors @ betas + 0.02 * rng.standard_normal((T, 10))
mispriced = priced + 0.006  # 0.6% a month of alpha on every asset

print(apt.grs(priced, factors).pvalue)  # large: no evidence against the model
print(apt.grs(mispriced, factors).pvalue)  # tiny: the model is rejected
```

**Assumptions.** The F distribution is exact when the residuals are i.i.d. normal and homoskedastic. It needs \(T > N + K\); with \(N\) close to \(T\) the test loses power fast.

**Reading the result.** The numerator \(\hat\alpha'\hat\Sigma^{-1}\hat\alpha\) is the squared Sharpe ratio a mean-variance investor gains by adding the test assets to the factors. GRS is that gain relative to the factors' own squared Sharpe ratio (\(1 + \hat\mu'\hat\Omega^{-1}\hat\mu\)), scaled to an F statistic.

`kan_zhou_f1` is the same statistic, reached through the spanning framework.

**Robust version.** `grs(test_assets, factors, robust=True, lags=...)` replaces the F test with the Wald test \(T\hat\alpha'\hat V_\alpha^{-1}\hat\alpha \sim \chi^2(N)\), with the GMM covariance of the intercepts, robust to non-normal, heteroskedastic and (with `lags`) autocorrelated residuals. It needs more periods than the F test to be accurate.

## Many assets: Pesaran-Yamagata

GRS needs \(T > N + K\) and inverts an \(N \times N\) covariance matrix. With hundreds of stocks, use `pesaran_yamagata`, which builds on the individual alpha t-statistics and corrects for cross-sectional dependence. It works when \(N\) exceeds \(T\).

```python
import numpy as np
import aptests as apt

rng = np.random.default_rng(2)
T, N = 120, 300
factors = 0.005 + 0.04 * rng.standard_normal((T, 2))
stocks = factors @ rng.uniform(0.5, 1.5, (2, N)) + 0.05 * rng.standard_normal((T, N))

res = apt.pesaran_yamagata(stocks, factors)
print(res.statistic, res.pvalue)  # J is standard normal under the null; one-sided
print(apt.pesaran_yamagata(stocks + 0.004, factors).pvalue)  # 0.4% a month of alpha: rejected
```

`threshold_p` (default 0.05) controls which residual correlations count when estimating cross-sectional dependence; `None` keeps them all. The default matches the R package spantest.

## Which to report

- Portfolios, monthly data, \(N\) well below \(T\): **GRS**.
- Individual stocks, or \(N\) near or above \(T\): **Pesaran-Yamagata**.
- For a probability that the model holds, given a prior on how wrong it could be: **[`bayes_alpha_test`](bayesian.md)**.
