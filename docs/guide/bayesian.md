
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



## Validation



aptests reproduces Barillas and Shanken's CAPM-versus-FF3 example (Bayes factor 0.13, posterior 11.6%). For one asset, its closed form matches direct numerical integration of the stated priors to \(10^{-6}\).
