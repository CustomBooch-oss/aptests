# Bayesian alpha test

How likely is the model? A p-value cannot say. `bayes_alpha_test`, the Bayesian GRS test of Barillas and Shanken (2018), gives a **Bayes factor** and a **posterior probability** of zero alphas.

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

A Bayes factor above 1 favours the model. `posterior_null` is the probability that the null holds. It starts from even odds by default.

## The prior on mispricing

How large could mispricing plausibly be? Under the alternative, alphas are drawn as \(\alpha \mid \Sigma \sim N(0, k\Sigma)\), where \(k\) answers that question.

Set `sharpe_multiple`, or pass `k`. With `sharpe_multiple=1.25`, you believe the test assets could raise the factors' Sharpe ratio by about 25%.

!!! warning "The Bayes factor depends on this prior"
    A very diffuse prior (huge \(k\)) always favours the null (Bartlett's paradox). Report results for a couple of values of `sharpe_multiple`.

??? note "Details: how `k` follows from the Sharpe ratio"
    Barillas and Shanken set \(k\) through the maximum Sharpe ratio you think is attainable, which ties the prior to a plausible Sharpe ratio:

    \[ k = \frac{Sh_{\max}^2 - Sh^2(F)}{N}, \qquad Sh_{\max} = m \times Sh(F) \]

    Here \(m\) is `sharpe_multiple` and \(Sh(F)\) is the sample Sharpe ratio of the factors' tangency portfolio.

## Options

- `k0 > 0` tests an approximate null: alphas small (\(\alpha \sim N(0, k_0\Sigma)\)) rather than exactly zero.
- `prior_null` (default 0.5) sets the model's prior probability. It changes `posterior_null`, not the Bayes factor.

## Comparing nested models

Is a smaller model, such as CAPM, as good as a bigger one, such as FF3? Pass the **extra factors** as `test_assets` (first argument) and the smaller model's factors as `factors` (second).

```python
mkt = factors[:, :1]
extra = factors[:, 1:]  # the factors FF3 adds to CAPM
res = apt.bayes_alpha_test(extra, mkt, sharpe_multiple=1.25)
print(res.posterior_null)  # probability that the smaller model is enough
```

`posterior_null` is now the probability that the smaller model is enough. The test assets cancel out of this comparison (Barillas and Shanken 2018), so you do not need to pass the test portfolios.

!!! warning "Not included: probabilities across many non-nested models"
    Chib, Zeng and Zhao (2020, *Journal of Finance*) show that such comparisons are not well defined under these priors, so aptests leaves them out.

??? note "Details: what is left out"
    Barillas and Shanken (2018, Section 3) compute posterior probabilities over all subsets of a set of factors.

## Which factors belong in the SDF: `bryzgalova_huang_julliard`

Bryzgalova, Huang and Julliard (2023) estimate the posterior probability that each candidate factor belongs in the SDF and average the SDF over all \(2^K\) models for \(K\) candidate factors.

```python
zoo = np.hstack([factors, 0.04 * rng.standard_normal((T, 2))])  # three factors and two useless ones
res = apt.bryzgalova_huang_julliard(portfolios, zoo, psi=20, intercept=False, rng=1)
print(res.summary())
res.probabilities  # posterior probability that each factor is in the SDF
res.risk_prices  # model-averaged prices of risk, per standard deviation of each factor
res.sdf  # the model-averaged SDF, one value per period
```

Read probabilities against the prior, not against a 1/2 threshold.

- Report a couple of values of `psi`. A small `psi` keeps every probability near its prior.
- The result comes from a Markov chain of `draws` steps: run it with two seeds and check that the inclusion probabilities agree.
- The example sets `intercept=False`: with an intercept, ten similar-beta portfolios say too little to tell factors apart.

??? note "Details: priors and options"
    A p-value says how surprising the data would be if the model held, not how likely the model is.

    A factor that prices the assets moves towards 1. A useless factor keeps its prior probability (about 1/2).

    Each model is weighted by its own posterior probability. The prior shrinks a factor's price of risk in proportion to how little it correlates with the test assets.

    So a weak or useless factor cannot earn a large price of risk by its near-zero betas, as it can in two-pass regressions. A useless factor keeps its prior inclusion probability because the data say nothing about it. Its price of risk is shrunk to zero, and the interval for that price covers zero.

    A small `psi` also shrinks every price of risk.

    - **`intercept=False`** makes the factors explain the level of the mean returns. With the default intercept only the differences between assets count.
    - **`psi`** sets how much of the test assets' squared Sharpe ratio the prior expects the factors to explain; `res.prior_sharpe` reports the implied Sharpe ratio (formula in the docstring). The authors use 1 to 10 on monthly data with many test assets. Choose it from the Sharpe ratio you think the factors can reach.
    - **`prior_inclusion=(a, b)`** is the Beta prior on each factor's inclusion: `(1, 1)` gives each factor prior probability 1/2, `(1, 9)` favours sparse models.
    - **`weighting="gls"`** weights pricing errors by the inverse correlation matrix of the test assets (their Proposition 4).

## Validation

aptests matches a published example and numerical integration.

??? note "Details: checks"
    - Barillas and Shanken's CAPM-versus-FF3 example: Bayes factor 0.13, posterior 11.6%.
    - For one asset, the closed form matches direct numerical integration of the stated priors to \(10^{-6}\).
