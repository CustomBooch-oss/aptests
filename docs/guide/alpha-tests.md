# Alpha tests

![One asset far above the line that the model draws through the others](../images/ideas/alpha.svg){ .idea }

Does a factor model price a set of test assets? Regress each asset's excess return on the factors:

\[ r_{it} = \alpha_i + \beta_i' f_t + \varepsilon_{it}. \]

The null is that all \(\alpha_i = 0\). With traded factors (excess returns of portfolios), zero alphas mean the factors span the tangency portfolio of factors plus test assets.

## Each asset's alpha: `alphas`

How large is each asset's alpha? `alphas` reports them with standard errors, as in the first table of most papers. The joint tests below ask whether all are zero together.

```python
import numpy as np
import aptests as apt

rng = np.random.default_rng(0)
factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((240, 10))

res = apt.alphas(portfolios, factors, lags=3)
res.alphas, res.tstats()  # classical OLS t-statistics
res.tstats("robust")  # Newey-West with 3 lags
res.unexplained_share
```

The result also holds the betas, each regression's R-squared and the summary statistics of Fama and French (2015). Below, \(\bar r_i\) is the asset's mean return minus the average of the mean returns, and \(A\) averages across assets.

| Attribute | Definition |
|---|---|
| `mean_absolute_alpha` | \(A\lvert a_i\rvert\) |
| `relative_mean_absolute_alpha` | \(A\lvert a_i\rvert / A\lvert \bar r_i\rvert\): alphas against the spread in mean returns to explain |
| `unexplained_share` | \(A(\hat\alpha_i^2)/A(\hat\mu_i^2)\): share of the cross-sectional variance of expected returns left unexplained |
| `mean_rsquared` | mean R-squared |

??? note "Details: the unexplained share"
    \(\hat\alpha_i^2 = a_i^2 - s^2(a_i)\) and \(\hat\mu_i^2 = \bar r_i^2 - s^2(\bar r_i)\) remove sampling error.

    The share is therefore like \(1 - R^2\) from regressing the assets' expected returns on their model-predicted expected returns. It can be slightly negative when the alphas are no larger than their sampling error.

??? note "Details: comparison with Fama and French (2015)"
    Kenneth French's 25 size/book-to-market portfolios over Fama and French's sample (July 1963 to December 2013), \(A\lvert a_i\rvert\) in percent a month:

    | Model | Source | \(A\lvert a_i\rvert\) | Relative value | Unexplained share |
    |---|---|---|---|---|
    | Three-factor | `alphas` | 0.098% | 0.53 | 0.41 |
    | Three-factor | Fama and French | 0.102% | 0.54 | 0.38 |
    | Five-factor | `alphas` | 0.094% | 0.51 | 0.28 |
    | Five-factor | Fama and French | 0.094% | 0.50 | 0.23 |

    French's data have been revised since. The GRS statistics on the same months are 3.57 and 3.12, against the 3.62 and 2.84 in their Table 5.

## GRS

Are all the alphas zero together? The Gibbons, Ross and Shanken (1989) test is the standard choice:

\[ \text{GRS} = \frac{T - N - K}{N}\,\frac{\hat\alpha' \hat\Sigma^{-1} \hat\alpha}{1 + \hat\mu' \hat\Omega^{-1} \hat\mu} \sim F(N,\ T - N - K). \]

Here \(\hat\Sigma\) is the residual covariance, and \(\hat\mu\), \(\hat\Omega\) are the factor means and covariance. All are maximum-likelihood estimates, dividing by \(T\).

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

A small p-value rejects the model. `kan_zhou_f1` is the same statistic, reached through the spanning framework.

- The F distribution is exact when the residuals are i.i.d. normal and homoskedastic.
- The test needs \(T > N + K\), where \(T\) is the number of periods, \(N\) the number of test assets, and \(K\) the number of factors. With \(N\) close to \(T\) it loses power fast.
- The robust version of the test allows for other residuals (details below).

??? note "Details: what the statistic measures"
    \(\hat\alpha'\hat\Sigma^{-1}\hat\alpha\) is the squared Sharpe ratio a mean-variance investor gains by adding the test assets to the factors.

    GRS is that gain relative to one plus the factors' own squared Sharpe ratio (\(1 + \hat\mu'\hat\Omega^{-1}\hat\mu\)), scaled to an F statistic.

??? note "Details: the robust version"
    `grs(test_assets, factors, robust=True, lags=...)` replaces the F test with the Wald statistic \(T\hat\alpha'\hat V_\alpha^{-1}\hat\alpha\). It uses the GMM covariance of the intercepts, robust to non-normal, heteroskedastic and (with `lags`) autocorrelated residuals.

    The limit of the statistic is \(\chi^2(N)\), which rejects far too often unless T is many times N. The p-value therefore comes from the fixed-b distribution (Hotelling's \(T^2\) without lags), with the \(T - K - 1\) degrees of freedom that the regression on \(K\) factors leaves. `fixed_b=False` gives the limit.

    The robust version still needs more periods than the F test, above all with several factors. With 25 assets and six factors it rejected a true model 21% of the time at the 5% level with 60 months, 11% with 120 and 7% with 240; the F test did so 5% of the time throughout ([table](../validation/many-assets.md#several-factors)). Use the F test when the residuals allow it, or fewer assets. With 95 portfolios and 120 months it rejects a true model far too often with either p-value ([figures](../validation/many-assets.md#published-tests-and-the-defaults)).

## Is the sample long enough? `grs_power`

Would a GRS test find a model that is wrong? A test that does not reject may only lack power. `grs_power` gives the chance of a rejection when the test assets would raise the highest attainable Sharpe ratio from that of the factors to a given level (Gibbons, Ross and Shanken 1989), both per period:

```python
annual = np.sqrt(12)
for months in (120, 240, 600):
    power = apt.grs_power(months, [5, 10, 25], 1, 0.7 / annual, factor_sharpe_ratio=0.4 / annual)
    print(months, power.round(2))  # with 5, 10 and 25 test assets
```

- A smaller p-value does not make a model the worse one. More factors leave less noise in the residuals, so the test finds smaller alphas. To compare models use [`compare_models`](model-comparison.md) or `rsquared_test`.
- Fewer, well-chosen test assets give more power than many that add nothing to the Sharpe ratio.

## Many assets: Pesaran-Yamagata

With hundreds of stocks, use `pesaran_yamagata`. GRS needs \(T > N + K\) and inverts an \(N \times N\) covariance matrix. The Pesaran-Yamagata test builds on the individual alpha t-statistics, corrects for cross-sectional dependence and works when \(N\) exceeds \(T\).

```python
import numpy as np
import aptests as apt

rng = np.random.default_rng(2)
T, N = 120, 300
factors = 0.005 + 0.04 * rng.standard_normal((T, 2))
stocks = factors @ rng.uniform(0.5, 1.5, (2, N)) + 0.05 * rng.standard_normal((T, N))

res = apt.pesaran_yamagata(stocks, factors)
print(res.statistic, res.pvalue)  # one-sided
print(apt.pesaran_yamagata(stocks + 0.004, factors).pvalue)  # 0.4% a month of alpha: rejected
```

The p-value is one-sided. The test assumes residuals that are not autocorrelated.

!!! warning "Autocorrelated residuals"
    `pesaran_yamagata` and `fan_liao_yao` have no `lags`, and even a small autocorrelation makes them reject a true model far too often. More assets make it worse. Use [`romano_wolf(..., lags="auto")`](multiple-testing.md#many-signals-against-a-benchmark-romano_wolf) then: it rejects the model if any asset has an alpha.

    Rejections of a true model at the 5% level (240 months, three factors, 1,000 samples):

    | Assets | Autocorrelation | `pesaran_yamagata` | `fan_liao_yao` | `romano_wolf(..., lags="auto")` |
    |---|---|---|---|---|
    | 25 | 0 | 5.4% | 5.6% | 4.7% |
    | 25 | 0.1 | 18.1% | 18.8% | 6.0% |
    | 25 | 0.2 | 42.1% | 42.8% | 6.4% |
    | 100 | 0 | 4.0% | 4.6% | 3.6% |
    | 100 | 0.1 | 38.1% | 39.5% | 4.6% |
    | 100 | 0.2 | 86.0% | 86.6% | 4.9% |

??? note "Details: options and the p-value"
    `threshold_p` (default 0.05) controls which residual correlations count when estimating cross-sectional dependence; `None` keeps them all. The statistic matches the R package spantest.

    Pesaran and Yamagata compare the statistic with a normal distribution. A sum of squares is skewed, so by default aptests uses a chi-square with the same mean and variance.

    In simulations the chi-square rejected a true null 5% of the time and the normal 6% to 7%. `small_sample=False` gives the published p-value.

## A few mispriced assets among many: `fan_liao_yao`

Are only a few of many assets mispriced? Tests on the sum of squared alphas, such as `pesaran_yamagata`, spread their power over all \(N\) alphas, so a few are lost among the others. `fan_liao_yao` (Fan, Liao and Yao 2015) adds a screen that one large alpha can pass.

```python
rng = np.random.default_rng(2)
T, N = 300, 500
factors = 0.005 + 0.04 * rng.standard_normal((T, 3))
stocks = factors @ rng.uniform(0.5, 1.5, (3, N)) + 0.05 * rng.standard_normal((T, N))
print(apt.fan_liao_yao(stocks, factors).test.pvalue)  # 0.62: no alpha

stocks[:, :2] += 0.012  # two mispriced stocks, 1.2% a month
res = apt.fan_liao_yao(stocks, factors)
print(res.test.pvalue, res.screened)  # 0.0, ['asset_0']: rejected, one of the two passes the screen
print(res.wald.pvalue, apt.pesaran_yamagata(stocks, factors).pvalue)  # 0.22 and 0.22: not rejected
```

`res.screened` names the assets whose alphas passed the screen; when it is empty, the test is the Wald test. `res.to_frame()` has a row per asset: its alpha, t-statistic and whether it passed `res.screening_threshold`.

- The test assumes residuals that are not autocorrelated (see the warning above).
- A smaller `threshold_c` than the default has more power and rejects a true null more often.
- When many assets each have a small alpha, the screen adds little. `pesaran_yamagata` was then the more powerful in simulations.

??? note "Details: the screen and the statistic"
    The screening term \(J_0\) is added to the standardized Wald statistic \(J_{wald}\). \(J_0\) is \(\sqrt N\) times the sum of the squared alpha t-statistics whose absolute values exceed `res.screening_threshold`. Estimation noise passes that level in at most about 1% of samples.

    Under the null almost no alpha passes, so \(J = J_0 + J_{wald}\) has the null distribution of \(J_{wald}\). One large alpha is enough to reject.

??? note "Details: thresholding and size in simulations"
    \(J_{wald}\) uses the residual covariance with its correlations below `threshold_c` \(\times \sqrt{\log N / T}\) set to zero. `thresholding="soft"`, the default, also shrinks the others; `"hard"` keeps them.

    Rejections of a true null at N = 100, T = 240 (`hard_threshold_size` in the validation script):

    | Thresholding | Rejections |
    |---|---|
    | `"hard"` | 7% to 11% |
    | `"soft"` | 2% to 6% |

    Fan, Liao and Yao leave the constant open. With the default 1.5 a true null was rejected at most 7% of the time in every simulated design, and up to 11% on 60 months resampled from Kenneth French's portfolios ([validation](../validation/many-assets.md)).

??? note "Details: the small-sample correction"
    By default aptests corrects the published formulas for the sample size (`small_sample=True`), as the authors' own code does in part. The test can then be used from about 120 periods. Its p-value too is from the chi-square described under Pesaran-Yamagata.

    Without the correction the test rejects a true null about a quarter of the time with \(T = 120\) and 300 assets. `small_sample=False, threshold_c=1` gives that test, the only one in aptests 2.0.0 and earlier.

## Are the residuals correlated across assets? `pesaran_cd`

Do the assets share something the factors leave out? `pesaran_cd` adds up the correlations between the residuals of all pairs of assets (Pesaran 2021):

\[ CD = \sqrt{\frac{2T}{N(N-1)}} \sum_{i<j} \hat\rho_{ij}. \]

```python
print(apt.pesaran_cd(stocks, factors, rng=0))
print(apt.pesaran_cd(stocks, factors[:, :1], rng=0))  # without the second factor: rejected
```

A large value means the assets share something the factors leave out. The test works when \(N\) exceeds \(T\). By default its p-value comes from random signs (`bootstrap`, with `rng` for a repeatable result).

!!! warning

    Correlations are added with their signs. A missing factor on which some assets load positively and others negatively can go unnoticed. [`residual_factor_check`](fama-macbeth.md#is-a-high-r-squared-real-residual_factor_check) measures what a missing factor leaves in the residuals, whether its loadings have the same sign or mixed signs.

??? note "Details: the robust default"
    \(CD\) is standard normal when the residuals are not correlated across assets and their variances are constant. When volatility moves in common, as in turbulent months, that test rejects 15% to 28% of the time at the 5% level.

    By default the sum is therefore divided by its own spread over the periods. It is compared with 999 samples in which the residuals keep their size and get random signs. `robust=False` gives Pesaran's test.

??? note "Details: size and missing factors"
    In 10,000 simulated samples Pesaran's version rejected independent residuals 4.6% to 6.2% of the time at the 5% level.

    In the same simulations it found a missing factor with positive loadings at least 92% of the time. It found one whose loadings average zero only 4% to 12% of the time.

    `advise` and `fama_macbeth` therefore also look for one component of the residuals that stands out, in which loadings of both signs do not cancel. Missing factor found with loadings that average zero and 25 assets or more (`missing_factor_rates`, [validation](../validation/many-assets.md)):

    | Method | Samples that found the factor |
    |---|---|
    | The component | 96% to 100% |
    | Robust `pesaran_cd` | 15% to 64% |

??? note "Details: French's 25 portfolios"
    July 1963 to December 2023. Each model leaves less in common, and all leave a great deal.

    | Model | Statistic | `robust=False` (Pesaran) |
    |---|---|---|
    | CAPM | 11.1 | 135 |
    | Three-factor | 5.9 | 36 |
    | Five-factor | 5.1 | 21 |

## Betas that change over time

Does the alpha come from a beta that rises when the market pays more? If a variable known *before* each period moves the betas, such as the dividend yield, add the factor times that variable as another factor (Ferson and Schadt 1996):

```python
rng = np.random.default_rng(4)
T = 480
z = rng.standard_normal(T)  # known before each month, standardised
market = 0.005 + 0.01 * z + 0.04 * rng.standard_normal(T)  # the market pays more when z is high
slopes = np.linspace(-0.6, 0.6, 10)
assets = (1 + np.outer(z, slopes)) * market[:, None] + 0.02 * rng.standard_normal((T, 10))

print(apt.grs(assets, market).pvalue)  # 0.001: rejected with constant betas
print(apt.grs(assets, np.column_stack([market, market * z])).pvalue)  # 0.17: no alpha once the betas move
```

Subtract the variable's mean first, so that the first beta is the average one. With several variables or factors, add a column for each product.

## Before and after a date

Did an anomaly fade after it was published? Test the *difference* between the two alphas. "Significant before, not significant after" is not evidence of a change: the later sample may only be shorter.

```python
rng = np.random.default_rng(5)
factors = 0.005 + 0.04 * rng.standard_normal((600, 3))
strategy = 0.2 * factors[:, 0] + 0.02 * rng.standard_normal(600)
strategy[:400] += 0.006  # 0.6% a month in the first 400 months, nothing after

before = apt.alphas(strategy[:400, None], factors[:400])
after = apt.alphas(strategy[400:, None], factors[400:])
change = after.alphas[0] - before.alphas[0]
error = np.hypot(before.std_errors("robust")[0], after.std_errors("robust")[0])
print(change.round(4), (change / error).round(2))  # -0.0074 -3.8: weaker, significant at 5%
```

Each sample has its own betas. The samples share no months, so the code adds the squared standard errors and takes the square root to get the standard error of the change.

!!! warning

    Fix the date in advance. The best-looking of many dates needs other critical values.

## Which to report

- Portfolios, monthly data, \(N\) well below \(T\): **GRS**.
- Individual stocks, or \(N\) near or above \(T\): **Pesaran-Yamagata**.
- For a probability that the model holds, given a prior on how wrong it could be: **[`bayes_alpha_test`](bayesian.md)**.
