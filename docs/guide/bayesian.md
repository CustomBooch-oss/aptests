# Bayesian alpha test

A p-value says how surprising the data would be if the model held. It does not say how likely the model is. `bayes_alpha_test` implements the Barillas and Shanken (2018) Bayesian version of the GRS test, which gives a **Bayes factor** and a **posterior probability** that the alphas are zero.

```python
import numpy as np
import aptests as apt

rng = np.random.default_rng(5)
T = 480
factors = 0.005 + 0.04 * rng.standard_normal((T, 3))
portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((T, 10))

res = apt.bayes_alpha_test(portfolios, factors, sharpe_multiple=1.25)
print(res.bayes_factor)  # ML(alpha = 0) / ML(alpha != 0); above 1 favours the model
print(res.posterior_null)  # probability the model holds, starting from 50/50
```

## The prior on mispricing

Under the alternative, alphas are drawn as \(\alpha \mid \Sigma \sim N(0, k\Sigma)\). The single number \(k\) says how large mispricing could plausibly be. Barillas and Shanken set it through the maximum Sharpe ratio you think is attainable:

\[ k = \frac{Sh_{\max}^2 - Sh^2(F)}{N}, \qquad Sh_{\max} = m \times Sh(F), \]

where \(m\) is `sharpe_multiple` and \(Sh(F)\) is the sample Sharpe ratio of the factors' tangency portfolio. With `sharpe_multiple=1.25`, you believe adding the test assets could raise the factors' Sharpe ratio by about 25%. Pass `k` directly to set it yourself.

The Bayes factor depends on this prior. A very diffuse prior (huge \(k\)) always favours the null (Bartlett's paradox), which is why the prior is tied to a plausible Sharpe ratio. Report results for a couple of values of `sharpe_multiple`.

## Options

- `k0 > 0` tests an approximate null: alphas small (\(\alpha \sim N(0, k_0\Sigma)\)) rather than exactly zero.
- `prior_null` sets the prior probability of the model (default 0.5). It changes `posterior_null` but not the Bayes factor.

## Comparing nested models

Is a smaller model as good as a bigger one, for example CAPM against FF3? Pass the **extra factors** as `test_assets` (first argument) and the smaller model's factors as `factors` (second argument):

```python
mkt = factors[:, :1]
extra = factors[:, 1:]  # the factors FF3 adds to CAPM
res = apt.bayes_alpha_test(extra, mkt, sharpe_multiple=1.25)
print(res.posterior_null)  # probability that the smaller model is enough
```

The test assets cancel out of this comparison (Barillas and Shanken 2018), so they are not needed.

!!! warning "Not included: probabilities across many non-nested models"
    Barillas and Shanken (2018, Section 3) also compute posterior probabilities over all subsets of a set of factors. Chib, Zeng and Zhao (2020, *Journal of Finance*) show that those comparisons are not well defined under these priors, so aptests leaves them out.

## Which factors belong in the SDF: `bryzgalova_huang_julliard`

Bryzgalova, Huang and Julliard (2023) give each candidate factor a posterior probability of belonging in the SDF, and average the SDF over all \(2^K\) models, each weighted by its own posterior probability. Their prior shrinks a factor's price of risk in proportion to how little it correlates with the test assets, so a weak or useless factor cannot earn a large price of risk by its near-zero betas, as it can in two-pass regressions.

```python
zoo = np.hstack([factors, 0.04 * rng.standard_normal((T, 2))])  # three factors and two useless ones
res = apt.bryzgalova_huang_julliard(portfolios, zoo, psi=20, intercept=False, rng=1)
print(res.summary())
res.probabilities  # posterior probability that each factor is in the SDF
res.risk_prices  # model-averaged prices of risk, per standard deviation of each factor
res.sdf  # the model-averaged SDF, one value per period
```

- **`intercept=False`** makes the factors explain the level of the mean returns. With the default intercept only the differences between assets count, and ten portfolios with similar betas say too little about them to tell the factors apart.
- **`psi`** sets how much of the test assets' squared Sharpe ratio the prior expects the factors to explain; `res.prior_sharpe` reports the Sharpe ratio it implies. A small `psi` shrinks every price of risk and keeps every probability near its prior. The authors use 1 to 10 on monthly data with many test assets; choose it from the Sharpe ratio you think the factors can reach, and report a couple of values.
- **`prior_inclusion=(a, b)`** is the Beta prior on each factor's inclusion: `(1, 1)` gives each factor prior probability 1/2, `(1, 9)` favours sparse models.
- **A useless factor keeps its prior probability** (about 1/2), because the data say nothing about it; its price of risk is shrunk to zero and its interval covers zero. A factor that prices the assets moves towards 1. Read the probabilities against the prior, not against 1/2 as a threshold.
- **`weighting="gls"`** weights pricing errors by the inverse correlation matrix of the test assets (their Proposition 4).
- The result comes from a Markov chain of `draws` steps: run it with two seeds and check that the probabilities agree.

## Validation

aptests reproduces Barillas and Shanken's CAPM-versus-FF3 example (Bayes factor 0.13, posterior 11.6%). For one asset, its closed form matches direct numerical integration of the stated priors to \(10^{-6}\).
