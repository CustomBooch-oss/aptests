# Alpha tests

![One asset far above the line that the model draws through the others](../images/ideas/alpha.svg){ .idea }

An alpha test asks whether a factor model prices a set of test assets. Each test asset's excess return is regressed on the factors,

\[ r_{it} = \alpha_i + \beta_i' f_t + \varepsilon_{it}, \]

and the null is that all \(\alpha_i = 0\). With traded factors (excess returns of portfolios), zero alphas mean the factors span the tangency portfolio of factors plus test assets.

## Each asset's alpha: `alphas`

The joint tests below say whether the alphas are zero together. `alphas` reports the alphas themselves, with standard errors, as in the first table of most papers:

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

The result also holds the betas, each regression's R-squared and the summary statistics of Fama and French (2015), with \(\bar r_i\) the asset's mean return minus the average of the mean returns and \(A\) an average across assets:

- `mean_absolute_alpha`, \(A|a_i|\);
- `relative_mean_absolute_alpha`, \(A|a_i| / A|\bar r_i|\): the alphas against the spread in mean returns there is to explain;
- `unexplained_share`, \(A(\hat\alpha_i^2)/A(\hat\mu_i^2)\): the share of the cross-sectional variance of expected returns the model leaves unexplained, with \(\hat\alpha_i^2 = a_i^2 - s^2(a_i)\) and \(\hat\mu_i^2 = \bar r_i^2 - s^2(\bar r_i)\) removing sampling error, so it is akin to \(1 - R^2\) of expected returns on the model's (it can be slightly negative when the alphas are no larger than their sampling error);
- `mean_rsquared`.

On Kenneth French's 25 size/book-to-market portfolios over Fama and French's sample (July 1963 to December 2013), the three-factor model gives \(A|a_i|\) = 0.098% a month, a relative value of 0.53 and an unexplained share of 0.41; the five-factor model 0.094%, 0.51 and 0.28. Fama and French report 0.102%, 0.54 and 0.38, and 0.094%, 0.50 and 0.23. French's data have been revised since: the GRS statistics on the same months are 3.57 and 3.12, against the 3.62 and 2.84 in their Table 5.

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

**Reading the result.** The numerator \(\hat\alpha'\hat\Sigma^{-1}\hat\alpha\) is the squared Sharpe ratio a mean-variance investor gains by adding the test assets to the factors. GRS is that gain relative to one plus the factors' own squared Sharpe ratio (\(1 + \hat\mu'\hat\Omega^{-1}\hat\mu\)), scaled to an F statistic.

`kan_zhou_f1` is the same statistic, reached through the spanning framework.

**Robust version.** `grs(test_assets, factors, robust=True, lags=...)` replaces the F test with the Wald statistic \(T\hat\alpha'\hat V_\alpha^{-1}\hat\alpha\), with the GMM covariance of the intercepts, robust to non-normal, heteroskedastic and (with `lags`) autocorrelated residuals. Its limit is \(\chi^2(N)\), which rejects far too often unless T is many times N, so the p-value is from the fixed-b distribution instead (Hotelling's \(T^2\) without lags); `fixed_b=False` gives the limit. It still needs more periods than the F test: with 95 portfolios and 120 months it rejects a true model far too often in either version ([figures](../validation/many-assets.md#published-tests-and-the-defaults)).

## Is the sample long enough? `grs_power`

A GRS test that does not reject may only lack power. Nor does a smaller p-value make a model the worse one: more factors leave less noise in the residuals, so the test finds smaller alphas. To compare models use [`compare_models`](model-comparison.md) or `rsquared_test`. `grs_power` gives the chance of a rejection when the test assets would raise the highest attainable Sharpe ratio from that of the factors to a given level (Gibbons, Ross and Shanken 1989), both per period:

```python
annual = np.sqrt(12)
for months in (120, 240, 600):
    power = apt.grs_power(months, [5, 10, 25], 1, 0.7 / annual, factor_sharpe_ratio=0.4 / annual)
    print(months, power.round(2))  # with 5, 10 and 25 test assets
```

Fewer, well-chosen test assets give more power than many that add nothing to the Sharpe ratio.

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
print(res.statistic, res.pvalue)  # one-sided
print(apt.pesaran_yamagata(stocks + 0.004, factors).pvalue)  # 0.4% a month of alpha: rejected
```

`threshold_p` (default 0.05) controls which residual correlations count when estimating cross-sectional dependence; `None` keeps them all. The statistic matches the R package spantest. The paper compares it with a normal distribution; a sum of squares is skewed, so by default aptests uses a chi-square with the same mean and variance, which rejected a true null 5% of the time in simulations where the normal rejected 6% to 7%. `small_sample=False` gives the paper's p-value.

## A few mispriced assets among many: `fan_liao_yao`

Tests built on the sum of squared alphas, such as `pesaran_yamagata`, spread their power over all \(N\) alphas. When only a few assets are mispriced, those alphas are lost among the others. Fan, Liao and Yao (2015) add a screening term \(J_0\) to the standardized Wald statistic \(J_{wald}\): it is \(\sqrt N\) times the sum of the squared t-statistics of the alphas that exceed a level, `res.screening_threshold`, that estimation noise passes in at most about 1% of samples. Under the null almost no alpha passes, so \(J = J_0 + J_{wald}\) has the null distribution of \(J_{wald}\); one large alpha is enough to reject.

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

`res.screened` names the assets whose alphas passed the screen; when it is empty, the test is the Wald test. `res.to_frame()` has a row per asset with its alpha, the alpha's t-statistic and whether it passed `res.screening_threshold`. \(J_{wald}\) uses the residual covariance with its correlations below `threshold_c` \(\times \sqrt{\log N / T}\) set to zero (`thresholding="soft"`, the default, also shrinks the others; `"hard"` keeps them, and rejected a true null 7% to 11% of the time at N = 100, T = 240, against 2% to 6% for `"soft"`: `hard_threshold_size` in the validation script). The paper leaves the constant open. With the default 1.5 a true null was rejected at most 7% of the time in every simulated design, and up to 11% on 60 months resampled from Kenneth French's portfolios ([validation](../validation/many-assets.md)); a smaller one has more power and rejects a true null more often.

By default aptests corrects the paper's formulas for the sample size (`small_sample=True`), as the authors' own code does in part, so the test can be used from about 120 periods. Its p-value too is from the chi-square described above. Without the correction it rejects a true null about a quarter of the time with \(T = 120\) and 300 assets: `small_sample=False, threshold_c=1` gives that test, the only one in aptests 2.0.0 and earlier. When many assets each have a small alpha, the screen adds little and `pesaran_yamagata` was the more powerful of the two in the same simulations. Both tests assume residuals that are not autocorrelated.

## Are the residuals correlated across assets? `pesaran_cd`

`pesaran_cd` adds up the correlations between the residuals of all pairs of assets (Pesaran 2021):

\[ CD = \sqrt{\frac{2T}{N(N-1)}} \sum_{i<j} \hat\rho_{ij}, \]

which is standard normal when the residuals are not correlated across assets and their variances are constant. When volatility moves in common, as in turbulent months, that test rejects 15% to 28% of the time at the 5% level. By default the sum is therefore divided by its own spread over the periods and compared with 999 samples in which the residuals keep their size and get random signs (`bootstrap`, with `rng` for a repeatable result); `robust=False` gives Pesaran's test. A large value means that the assets share something the factors leave out.

```python
print(apt.pesaran_cd(stocks, factors, rng=0))
print(apt.pesaran_cd(stocks, factors[:, :1], rng=0))  # without the second factor: rejected
```

It works when \(N\) exceeds \(T\). In 10,000 simulated samples Pesaran's version rejected independent residuals 4.6% to 6.2% of the time at the 5% level. The correlations are added with their signs, so a missing factor on which some assets load positively and others negatively can go unnoticed: in the same simulations it found a missing factor with positive loadings at least 92% of the time, and one whose loadings average zero only 4% to 12% of the time. [`residual_factor_check`](fama-macbeth.md#is-a-high-r-squared-real-residual_factor_check) measures what both kinds leave behind.

On French's 25 portfolios, July 1963 to December 2023, the statistic is 11.1 for the CAPM, 5.9 for the three-factor model and 5.1 for the five-factor model (135, 36 and 21 with `robust=False`, Pesaran's version): each model leaves less in common, and all leave a great deal.

`advise` and `fama_macbeth` therefore also look for one component of the residuals that stands out, in which loadings of both signs do not cancel. With loadings that average zero and 25 assets or more it found the missing factor in 96% to 100% of simulated samples, the robust `pesaran_cd` in 15% to 63% (`missing_factor_rates`, [validation](../validation/many-assets.md)).

## Betas that change over time

An alpha from constant betas can be a beta that rises when the market pays more. If a variable known *before* each period moves the betas, such as the dividend yield, add the factor times that variable as another factor (Ferson and Schadt 1996):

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

Each period has its own betas, and the two samples share no months, so their errors add up. The date must be fixed in advance: the best-looking of many dates needs other critical values.

## Which to report

- Portfolios, monthly data, \(N\) well below \(T\): **GRS**.
- Individual stocks, or \(N\) near or above \(T\): **Pesaran-Yamagata**.
- For a probability that the model holds, given a prior on how wrong it could be: **[`bayes_alpha_test`](bayesian.md)**.
