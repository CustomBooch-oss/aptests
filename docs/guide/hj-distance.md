# Hansen-Jagannathan distance

How badly does a linear stochastic discount factor (SDF) misprice a set of assets? An SDF \(m_t\) prices them if \(E[R_t m_t] = q\), where \(q\) are the prices (1 for gross returns). `hj_distance` takes a linear SDF in the factors,

\[ m_t = \lambda_0 + \lambda_1' f_t, \]

and finds the smallest distance \(\delta\). It can compare models with different factors on the same assets.

??? note "Details: definition of the distance"
    The function finds the \(\lambda\) that minimises the pricing errors \(g(\lambda) = E[R m] - q\), weighted by the inverse second-moment matrix of returns \(G = E[RR']\):

    \[ \delta^2 = \min_\lambda\ g(\lambda)' G^{-1} g(\lambda). \]

    \(\delta\) is the largest pricing error the SDF makes on any portfolio of the assets with unit second moment. The weighting matrix does not depend on the model, which is why models can be compared.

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

!!! warning "Use gross returns"
    With the default prices of 1, pass gross returns (1 + r). From excess returns, pass 1 + r + the risk-free rate. For other payoffs, such as managed portfolios, pass their `prices`, which must not all be zero.

## Standard errors of the SDF coefficients

`res.params` holds \(\hat\lambda\). `res.std_errors(kind)`, `res.tstats(kind)`, `res.pvalues(kind)` and `res.conf_int(kind)` give inference, with two choices:

- `kind = "misspecification_robust"` (the default), valid when the SDF does not price the assets exactly;
- `"robust"`, for a correctly specified SDF.

??? note "Details: the two kinds of standard error"
    The misspecification-robust errors follow Kan and Robotti (2009) and Gospodinov, Kan and Robotti (2014). Both kinds are robust to heteroskedasticity and, with `lags`, autocorrelation.

    The misspecification-robust errors match the leave-one-out jackknife within 0.3% at T = 2000. In three samples of a misspecified model the `"robust"` errors were 2% to 17% too small.

## Choosing the factors: `hj_factor_selection`

Which factors belong in the SDF? `hj_factor_selection` drops them one at a time, using misspecification-robust t-statistics.

```python
res = apt.hj_factor_selection(gross, factors)
print(res.summary())  # factors kept, factors dropped in order
res.to_frame()  # each factor's last t-statistic and the step at which it was dropped
```

`res.steps` holds each model's t-statistics. `res.hj_distance` is the final model (`None` if every factor was dropped).

!!! warning "Do not select with the usual robust t-statistics"
    In a misspecified model they reject far too often for a useless factor, which then looks as if it improves the model. The useless factor also distorts the other coefficients' estimates and t-statistics.

??? note "Details: the procedure and simulations"
    The procedure fits `hj_distance` with all K factors. It drops the factor with the smallest \(|t|\) among those not significant at the Bonferroni level \((1 - \text{confidence\_level})/K\), then refits. It stops when every remaining factor is significant or none is left.

    The constant always stays. Dropping one factor at a time keeps useful factors when only a combination of them is useless.

    Gospodinov, Kan and Robotti (2014) show the problem with `"robust"` t-statistics. The misspecification-robust t-statistic stays valid (conservative when a useless factor is present).

    The 10,000 simulations are like their Table 4: gross returns on 25 assets, two priced factors, one factor correlated with the returns but unpriced and one useless factor.

    How often the procedure kept the useless factor:

    | Model | t-statistics | Kept, at T = 200, 600 and 1000 |
    | :--- | :--- | :--- |
    | Misspecified | misspecification-robust | 0.9% to 1.3% |
    | Misspecified | usual robust | 20%, 40% and 52% |

    In the misspecified simulations, the usual robust t-statistics kept the useless factor more often as T grew. When the model is correctly specified they kept the useless factor about 1% of the time, and the misspecification-robust ones 0.1%.

    The priced factors survived more often as T grew. With misspecification, the two survived 64% and 16% of the time at T = 600, and 83% and 28% at T = 1000.

## The specification test

Is \(\delta = 0\)? The Jagannathan-Wang test answers this (Jagannathan and Wang 1996). The test needs more assets than SDF parameters: \(N > K + 1\), where \(N\) is the number of test assets and \(K\) is the number of factors. The extra parameter is the constant. Below, \(T\) is the number of sample periods. By default the p-value comes from 999 bootstrap samples; `rng` makes the result repeatable. `lags` sets Newey-West lags for the covariance of the pricing errors.

- `bootstrap=0` gives the asymptotic p-value, which over-rejects in small samples, badly when \(N\) is not small relative to \(T\).
- In the simulations with 25 test assets, the bootstrap rejected a correct model less often than the 5% level called for.
- With N above roughly half of T the bootstrap stops with an error. The limit then rejects nearly every true model, so use fewer assets.

??? note "Details: limit, bootstrap and size"
    **Limit.** Under the null, \(T\hat\delta^2\) converges to a weighted sum of \(N - K - 1\) independent \(\chi^2_1\) variables, not to a \(\chi^2\). The weights are in `res.weights`. The p-value uses Imhof's (1961) exact inversion, also available as `weighted_chi2_sf`.

    **Bootstrap.** The periods are resampled (in blocks of `lags + 1`). The pricing errors are recentred so that the model holds in every resample (Hall and Horowitz 1996). A resample holds about 63% of the periods.

    In simulations with \(T = 300\), the bootstrap rejected a correct SDF 4.5% of the time at the 5% level, against 6.0% for the asymptotic test. It had about the same power against a wrong one.

    With 25 test assets priced exactly by one factor, rejections at the 5% level were:

    | \(T\) | Limit (`gmm_many_assets_size`) | Bootstrap |
    | :--- | :--- | :--- |
    | 120 | 25% | 1.9% |
    | 240 | 13% | 3.9% |
    | 600 | 7.5% | 4.3% |

    With \(N = 8\) and \(T = 3000\) the size of the limit is 5.1%.
