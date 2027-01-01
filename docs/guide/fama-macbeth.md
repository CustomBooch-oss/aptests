# Fama-MacBeth and standard errors

Which factors earn a risk premium, and how large is it? `fama_macbeth` answers with the two-pass cross-sectional regression:

1. **First pass.** Regress each test asset on the factors over the full sample to get betas \(\hat B\).
2. **Second pass.** Regress mean returns on the betas: \(\hat\gamma = (X'WX)^{-1}X'W\bar R\), with \(X = [\mathbf 1, \hat B]\).

```python
import numpy as np
import aptests as apt

rng = np.random.default_rng(3)
T = 360
factors = 0.005 + 0.04 * rng.standard_normal((T, 3))
portfolios = (
    factors @ rng.uniform(0.3, 1.5, (3, 25))
    + 0.003 * rng.standard_normal(25)
    + 0.02 * rng.standard_normal((T, 25))
)

res = apt.fama_macbeth(portfolios, factors)
print(res.names)  # ['const', 'factor_0', 'factor_1', 'factor_2']
print(res.risk_premia)  # risk premia (per period)
print(res.rsquared)  # cross-sectional R^2
for kind in ("fama_macbeth", "shanken", "robust", "misspecification_robust"):
    print(kind, res.tstats(kind))
```

The result holds the premia per period, the cross-sectional \(R^2\) and t-statistics under four kinds of standard error.

Before reading the premia, check:

- **Are they identified?** A useless factor can look priced. See [Useless factors and identification](identification.md).
- **Does the model leave out a factor?** A priced missing factor with loadings related to the betas biases the premia, and no standard error repairs that. With many test assets, use [`giglio_xiu`](#omitted-factors-giglio_xiu).
- **Are the regressors characteristics?** For observed characteristics such as size, instead of betas, use [`characteristic_premia`](sorts.md).

??? note "Details: relation to Fama and MacBeth (1973)"
    Fama and MacBeth (1973) run the second pass every period and average. With full-sample betas this gives exactly the same \(\hat\gamma\), so aptests computes it in one step.

## The four standard errors

Which standard error should you report? They differ in what they allow for.

| `kind` | Accounts for estimated betas | Heteroskedasticity / autocorrelation | Valid if the model misprices the assets |
|---|---|---|---|
| `"fama_macbeth"` | no | heteroskedasticity, through the time series of estimates; no autocorrelation | no |
| `"shanken"` | yes (Shanken 1992) | no (i.i.d. homoskedastic) | no |
| `"robust"` | yes | yes (`lags` for Newey-West) | no |
| `"misspecification_robust"` | yes | yes | **yes** (Kan, Robotti and Shanken 2013) |

Exact pricing is a strong assumption. Without it, only the misspecification-robust errors are valid. Report them, and show the others alongside if a conclusion depends on the choice.

!!! warning "Robust to misspecification does not mean unbiased"
    These errors are right for the premia *of the model as given*. They do not move the estimates towards the true premia when a priced factor is missing.

    The printed result warns when the residuals share a factor that stands out (`res.missing_factor`). No warning is no proof, especially with few assets or a weak missing factor.

??? note "Details: missing factors in simulations and on real data"
    A missing factor whose loadings are related to the betas, 100 assets, T = 600, true premium 0.20% a month, 2,000 simulations (`missing_factor_rates`):

    | Estimator | Average estimate | 95% interval held the truth |
    |---|---|---|
    | `fama_macbeth` | 0.50% | 61% |
    | `giglio_xiu` | 0.21% | 95% |

    In the same simulations the warning came in at most 1.5% of samples with nothing missing, also with volatility that moves in common or autocorrelated residuals.

    | Missing factor and assets | Warning found it |
    |---|---|
    | 25 assets or more | 96% to 100% |
    | ten assets | 53% to 87% |
    | a weak one, 25 assets | 14% to 83% |

    Expect the warning on real data. Kenneth French's 25- and 100-portfolio size and book-to-market sets, and his ten momentum portfolios, all set it off with the CAPM, the three-factor model and the five-factor model. His 17 industries do not.

??? note "Details: how much the choice matters"
    On the Fama-French 25 portfolios with the three-factor model, the market premium has t = −2.07 with the classic errors and −1.92 once misspecification is allowed (see the [example](../fama-french.md)).

    With GLS weights and real mispricing, the errors that assume a correct model can be far too small.

## Options

- `weighting="gls"` uses \(W = \hat V_R^{-1}\), the inverse sample covariance of returns. GLS is more efficient when the model is right, but more sensitive to misspecification. The robust errors account for estimating \(W\).
- `intercept=False` drops the zero-beta rate. Use it with excess returns when the model implies a zero intercept.
- `lags` sets Newey-West lags for the two robust covariances: a number, `"auto"`, `"andrews"` or `"llsw"` (see [below](#choosing-the-lags)).
- `unbalanced=True` is for test assets with missing returns (see [below](#assets-with-missing-returns-unbalancedtrue)).
- `bootstrap=999` (with an `rng`) re-estimates the premia on resampled periods. It adds a fifth standard-error type, `"bootstrap"`, with percentile intervals from `res.conf_int("bootstrap")`.

??? note "Details: the bootstrap"
    The 999 resamples draw returns and factors together, in blocks of `lags + 1`, as Burnside (2011) does. The draws are in `res.bootstrap_draws`.

    With one non-traded factor and ten assets, 95% percentile intervals with 999 draws covered the true premium as follows (10,000 simulations, `bootstrap_coverage` in `scripts/validation.py`):

    | \(T\) | Coverage |
    |---|---|
    | 120 | 95.6% |
    | 600 | 94.5% |

## Choosing the lags

How many Newey-West lags should you use? Every function with `lags` takes the same values. The default, `0`, handles heteroskedasticity but not autocorrelation.

With few assets, use `"andrews"` for t-tests and `"llsw"` for joint tests. Choose a number by hand only for a known reason, such as overlapping returns over \(h\) periods, which need \(h - 1\).

!!! warning "Lags do not repair everything"
    Newey-West standard errors are too small when autocorrelation is strong. No choice of lags repairs a joint test of many assets in a short sample.

- Too many lags make the usual p-values too small, even without autocorrelation.
- `"andrews"` needs more than twice as many periods as moments, and raises an error otherwise.
- `"andrews"` does not work with `bootstrap`, which needs a number or `"auto"`.

The fixed-b distribution of Kiefer and Vogelsang (2005) allows for the lags used, so many lags no longer make p-values too small. The test functions (`grs(robust=True)`, `csrt(robust=True)`, `sdf_gmm`, `sharpe_test`, `traded_premia_test` and others) use it by default, except with `lags="andrews"`.

`fixed_b=False` turns it off. The `pvalues`, `conf_int` and `wald_test` of a result take `fixed_b=True`:

```python
res = apt.alphas(portfolios, factors, lags=24)
res.pvalues("robust", fixed_b=True)
apt.grs(portfolios[:, :5], factors, robust=True, lags=24)  # fixed-b by default
```

Fixed-b does not repair too few lags: the residuals' autocorrelation is still left out. It also costs power.

??? note "Details: every value of `lags`"
    | `lags` | What it does |
    |---|---|
    | `0` (default) | robust to heteroskedasticity, not to autocorrelation |
    | a number | Newey-West with that many lags |
    | `"auto"` | Newey-West with the number of lags chosen by the Newey and West (1994) rule, as R's `sandwich::bwNeweyWest` does without prewhitening, except that a negative estimate of the long-run variance gives 0 lags; the result's `lags` holds the number. The rule adds up the columns of the moments (each estimate's influence function, period by period), each first divided by its root mean square, so that the number does not depend on units. In tests of several assets or factors it can still change with their signs; pass a number for a result that does not. It does not change with the order of the assets: where a test uses differences to one asset (`rank_test`, `premia_test` and `beta_test(null="equal")`), the number is chosen from the assets less their average. With `bootstrap`, the block length instead, by Politis and White (2004) as corrected by Patton, Politis and White (2009) |
    | `"llsw"` | Newey-West with \(1.3\sqrt T - 1\) lags, rounded (19 at T = 240), the bandwidth Lazarus, Lewis, Stock and Watson (2018) recommend together with `fixed_b=True` |
    | `"andrews"` | a first-order vector autoregression takes out most of the autocorrelation (prewhitening), and the quadratic-spectral kernel with Andrews' (1991) automatic bandwidth handles the rest (Andrews and Monahan 1992); equal to R's `sandwich::lrvar(type = "Andrews", adjust = FALSE)` on moments of the same size. It can change a little with the order of the assets where a test uses differences, and it is not the same with time reversed |

    `"andrews"` fits an autoregression to all the moments of a test, hence its limit on periods.

??? note "Details: size with autocorrelated residuals"
    Ten assets, 600 months, residuals with first-order autocorrelation 0.5. t-tests of a true zero alpha rejected this often at the 5% level (10,000 samples):

    | `lags=0` | `lags=4` | `lags="auto"` | `lags="andrews"` |
    |---|---|---|---|
    | 25.8% | 9.6% | 7.5% | 5.5% |

    The robust `grs` with its chi-square p-values still rejected 12% of the time in this design, and 49% with 120 months.

??? note "Details: joint tests with the Andrews choice"
    `"andrews"` has no fixed-b p-value, so a joint test with it uses the chi-square one.

    Robust `grs` rejections of a true model, 240 months, one factor, residuals without autocorrelation (2,000 samples each):

    | Assets | `"andrews"` | `"auto"` and `"llsw"` |
    |---|---|---|
    | 5 | 8% | 5% to 6% |
    | 10 | 12% | 5% to 6% |
    | 25 | 42% | 5% to 6% |

    With an autocorrelation of 0.5 and 10 assets, `"andrews"` rejected 26%, `"auto"` 18% and `"llsw"` 13%. With 25 assets all three rejected over 40%.

??? note "Details: the block length with `bootstrap`"
    The bootstrap's blocks are `lags + 1` periods long. With `bootstrap`, `"auto"` chooses that number from different series: returns and factors in `fama_macbeth`, `four_split` and `hj_distance`, the residuals in `beta_test`, `rank_test` and `romano_wolf`, the factors in `harvey_liu`, the differences between neighbouring portfolios in `monotonicity_test`, and the losses in `model_confidence_set`.

    It follows Politis and White (2004) as corrected by Patton, Politis and White (2009), taking the longest over the series. The same lags then enter the statistic. It equals `b.star(round = TRUE)` of the R package np on 35 series.

??? note "Details: too many lags and fixed-b"
    The usual p-values assume that the number of lags is small relative to T. Kiefer and Vogelsang (2005) give critical values for when it is not. With independent residuals and 240 months, a 5% t-test of a true zero alpha rejected this often (10,000 samples, `lag_size`):

    | `lags` | 0 | 4 | 12 | 24 | 60 | 120 | 239 |
    |---|---|---|---|---|---|---|---|
    | rejected | 5.2% | 5.7% | 6.7% | 8.4% | 13.2% | 21.2% | 33.6% |

    The automatic choices grow slowly with T and pick few lags when the autocorrelation is weak.

    The same design with fixed-b, 5% tests (`fixed_b_rates`, 10,000 samples):

    | Test | Fixed-b | Without fixed-b |
    |---|---|---|
    | t-tests, 0 to 120 lags | 4.7% to 4.9% | |
    | robust GRS, five assets, 4 and 24 lags | 4.9% | 8.2% and 26.1% |
    | t-tests, AR(1) residuals of 0.5, 12 to 120 lags | 5.2% to 6.4% | 8.4% to 21.9% |

    Fixed-b does not repair too few lags: with 0 or 4 lags, or `"auto"` (7.9%), the residuals' autocorrelation is still left out. `lags="llsw"` (19 lags at T = 240) with `fixed_b=True` rejected 4.9% with independent and 5.9% with AR(1) residuals, with power 27%.

    Power, with every alpha 0.3% a month:

    | t-tests | 12 lags | 120 lags |
    |---|---|---|
    | fixed-b | 29% | 21% |
    | usual (over-sized) | 34% | 50% |

    The fixed-b distribution is simulated, with 10,000 draws that are the same in every call, so a p-value near 5% is accurate to about half a point. With more than 5,000 periods, few lags and more than T / (lags + 1) restrictions it is also too large (about 5.8% for a true 5.0% at twice that number).

## Assets with missing returns: `unbalanced=True`

What if assets have gaps, or start at different dates? By default, every asset must have a return in every period. Set `dropna=True` to drop periods with any missing return, though that can leave very little data. `unbalanced=True` uses every return there is:

```python
import numpy as np
import aptests as apt

rng = np.random.default_rng(4)
two_factors = 0.005 + 0.04 * rng.standard_normal((240, 2))
stocks = two_factors @ rng.uniform(0.3, 1.7, (2, 50)) + 0.06 * rng.standard_normal((240, 50))
stocks[:120, ::2] = np.nan  # half the stocks start in the middle of the sample
stocks[rng.random(stocks.shape) < 0.05] = np.nan

res = apt.fama_macbeth(stocks, two_factors, unbalanced=True, lags=3)
print(res)  # dropna=True would keep only a few periods
```

1. Each asset's betas come from the periods in which it has a return.
2. Each period has its own cross-sectional regression, on the assets with a return then.
3. The premia average the per-period estimates. Their standard error comes from how those estimates vary over time, with `lags` if given.

!!! warning "Missing must mean missing at random"
    A stock that disappears because it failed needs its delisting return.

- The only standard error is `"fama_macbeth"`, which ignores that the betas are estimated. The Shanken and misspecification-robust formulas are derived for complete panels.
- Short histories give noisy betas, which pull premia towards zero. Leave out assets with few returns first (a common rule asks for two years or more of monthly data).
- Every period counts the same, however few assets it has. A period with too few to identify the premia is left out and counted in `res.n_dropped`.

??? note "Details: size in simulations"
    Half of 25 assets start in the middle and 5% of the other returns are missing. A true premium was rejected 4.5% to 5.0% of the time at the 5% level (10,000 simulated samples).

## Do a few assets drive the result? `leave_out`

`leave_out(test_assets, factors)` shows how much the result depends on particular assets. It repeats the regression without each test asset in turn, or without each group that `groups` names:

```python
table = apt.leave_out(stocks[120:, 1::4], two_factors[120:], dropna=True)
print(table.to_frame())
print(apt.leave_out(stocks[120:, 1::4], two_factors[120:], groups={"first two": [0, 1]}, dropna=True))
```

`left_out` holds the full result of each regression.

!!! warning
    The table is a description. Choosing the assets after looking at it invalidates the standard errors of what remains.

??? note "Details: an example on French's portfolios"
    On Kenneth French's 25 size/book-to-market portfolios (1963-2023) the OLS \(R^2\) of the three-factor model is 0.63. Without the small-growth portfolio alone it is 0.75. Without any other single portfolio it is between 0.58 and 0.69.

## How precise is the R-squared?

`res.rsquared_std_error` is the standard error of the cross-sectional \(R^2\) from Kan, Robotti and Shanken (2013), valid when the model is misspecified. It is usually large. When the true \(R^2\) is 1 or close to it, it is too small: with a true model of 25 assets, \(R^2\) plus 1.96 standard errors stayed below 1 in 4.5% of samples of 240 months and 10.9% of 1,200 months, against 2.5% if the standard error were right. Use `rsquared_value_test` below for that question. Lewellen, Nagel and Shanken (2010) make the same point: a high sample \(R^2\) on size/book-to-market portfolios says little.

`rsquared_value_test(test_assets, factors, null="one")` tests that the OLS \(R^2\) is 1: the model prices the assets exactly. With `null="zero"` it tests that \(R^2\) is 0: the factors explain none of the cross-section.

- Both tests apply to the OLS regression with an intercept.
- Both are robust to heteroskedasticity and, with `lags`, autocorrelation.
- To compare two models' \(R^2\), use [`rsquared_test`](model-comparison.md).

??? note "Details: the tests, their size and an example"
    The tests follow Kan, Robotti and Shanken (2013). Their statistics, \(T(1 - \hat R^2)\) and \(T\hat R^2\), converge to weighted sums of \(\chi^2_1\) variables, and the p-values come from `weighted_chi2_sf`.

    With \(N = 10\) and one factor, they rejected a true null 4.3% to 5.0% of the time at the 5% level, with \(T = 240\) and \(T = 600\) (10,000 simulations, `rsquared_value_size`).

    French's 25 size/book-to-market portfolios (1963-2023, `lags=3`):

    | Model | OLS \(R^2\) | Standard error |
    |---|---|---|
    | three-factor | 0.63 | 0.16 |
    | five-factor | 0.75 | 0.12 |

    With `lags=3`, the three-factor model's \(R^2\) is significantly below 1 (p = 3e-5) and above 0 (p = 0.04).

## Is a high R-squared real? `residual_factor_check`

It may not be, if the factors are only weakly correlated with the true ones. Kleibergen and Zhan (2015) show that the OLS cross-sectional \(R^2\) can then be large even for useless factors. Their check measures the factor structure left in the first-pass residuals:

```python
chk = apt.residual_factor_check(portfolios, factors)  # n_components=3
print(chk.share, chk.raw_share)  # residuals, and the demeaned returns themselves
print(chk.summary())
```

`share` is the part of the residual variation in the largest principal components. `raw_share` is the same for the returns.

- A residual share near the returns' share means the factors explain little of the factor structure. A high \(R^2\) is then no evidence for the model.
- For 25 portfolios, Kleibergen and Zhan suggest a share of about 0.5-0.6 or less lets you read \(R^2\) at face value.
- This is a descriptive statistic, not a test.

??? note "Details: definition, French's portfolios and simulations"
    For the eigenvalues of the residual covariance, `share` is \((\lambda_1 + \lambda_2 + \lambda_3) / (\lambda_1 + \dots + \lambda_N)\). The missed factor structure stays in the residuals, and the OLS \(R^2\) converges to a random variable.

    Share held by the three largest components, French's 25 portfolios (1963-2023):

    | Series | Share | Kleibergen and Zhan, 1952-2001 |
    |---|---|---|
    | returns | 93% | |
    | residuals, market alone | 79% | 82% |
    | residuals, three Fama-French factors | 43% | 38% |

    In 10,000 simulations in the design of Kleibergen and Zhan (25 assets, T = 141, three priced factors), the median residual share was:

    | Factors in the model | Median residual share |
    |---|---|
    | one true | 77% |
    | two true | 57% |
    | three true | 35% |
    | one to three useless | 94%, the returns' own share |

    The median \(R^2\) with three useless factors (0.43) exceeded that with one true factor (0.05).

## Does a traded factor price itself? `traded_premia_test`

A traded factor is a portfolio, so its premium should equal its mean excess return. `traded_premia_test(test_assets, factors)` tests \(\gamma_k = E[f_k]\) for each factor, with the misspecification-robust variance (and `lags`).

- Read only the results for traded factors.
- Consider including the factors among the test assets, as Lewellen, Nagel and Shanken (2010) recommend.

??? note "Details: the prescription and size"
    Lewellen, Nagel and Shanken (2010) make this one of their prescriptions: a model whose market premium is far from the mean market return is suspect, however high its \(R^2\).

    In simulations with \(T = 600\) the test rejected a true null 5% of the time at the 5% level.

## Are all the premia zero? `wald_test`

`res.wald_test(kind)` tests that all the factors' premia are zero. In the formula below, \(\gamma_1\) is the vector of factor premia, excluding the intercept. It takes any of the four covariances, by default the misspecification-robust one:

\[ \hat\gamma_1' \hat V^{-1} \hat\gamma_1 \sim \chi^2_K \]

With one factor the statistic is the squared t-statistic.

## Are the pricing errors zero? `csrt`

`csrt(test_assets, factors)` tests that the model prices the test assets exactly, as in Shanken (1985). Unlike GRS, it also applies to non-traded factors. The default uses a finite-sample F approximation for i.i.d. normal errors.

`csrt(..., robust=True, lags=...)` is robust to heteroskedasticity and autocorrelation, with a fixed-b p-value.

!!! warning
    With `fixed_b=False`, the robust version's chi-square p-value over-rejects in short samples and with many assets.

??? note "Details: construction, size and French's portfolios"
    The test uses the OLS pricing errors in the \(N - P\) dimensions orthogonal to \([\mathbf 1, \hat B]\). Their covariance comes from the time-series residuals times \(1 + \hat c\), Shanken's correction for estimated betas. The p-value uses his \(F(N - P, T - N + 1)\) approximation.

    The robust version is that of Kan, Robotti and Shanken (2013). With a fixed-b p-value, the robust test rejected in 5.5% of samples with \(T = 120\), \(N = 25\).

    Rejections at the 5% level (`alpha_and_beta_rates`):

    | \(T\) | \(N\) | Robust, \(\chi^2(N - P)\) (`fixed_b=False`) | F version |
    |---|---|---|---|
    | 120 | 10 | 7.7% | 4.3% |
    | 120 | 25 | 24.8% | 5.2% |
    | 600 | 25 | 7.2% | 5.1% |

    On French's 25 portfolios the test rejects the CAPM (p = 6e-7), the three-factor model (p = 2e-5) and the five-factor model (p = 8e-5).

## Omitted factors: `giglio_xiu`

What if the model leaves out factors the test assets load on, or the factor is measured with noise? Two-pass premia are then biased. The three-pass estimator `giglio_xiu(test_assets, factors)` of Giglio and Xiu (2021) avoids both problems:

1. Extract latent factors from the test assets by principal components.
2. Estimate their premia by a cross-sectional regression.
3. Map them to the observable factors by a time-series regression.

Their criterion chooses the number of latent factors (`res.n_components`), or you set `n_components`. `res.std_errors()` are the standard errors of their Theorem 4, with `lags` Newey-West lags.

- It needs a large cross-section: at least 20 test assets, preferably hundreds. There may be more assets than periods.
- The zero-beta rate (`const`) is less reliable in short samples.

??? note "Details: coverage in simulations"
    100 assets on three latent factors, one observed factor that proxies two of them with noise, premium 0.45%, 10,000 simulations (`giglio_xiu_coverage`). The 95% intervals covered the true premium 95.6% of the time with T = 600 and with T = 120.

    With T = 600 the bias was -0.9 basis points. Fama-MacBeth on the observed factor, which leaves out the third factor, had +2.5.

    The `const` interval covered 94.5% with T = 600 and 92.7% with T = 120. With T = 120 `const` was too high by 4 basis points on average, a third of its standard deviation.

## Weak and missing factors together: `four_split`

What if a factor is weak (small betas) and the errors share a strong factor that the model leaves out? The two-pass premium is then not even consistent, and its t-statistics are not normal (Anatolyev and Mikusheva 2022). Their four-split estimator, `four_split`, addresses this case.

It needs excess returns: it has no zero-beta rate, and a nonzero one goes into the premia.

!!! warning "A missing factor with a large premium"
    The estimator removes the missing factor's movements, not a large premium of its own, which then biases the others. **If the missing factor may earn a premium, use `giglio_xiu` instead.**

    The two can disagree. If the missing factors move many of the test assets, believe `giglio_xiu`.

```python
rng = np.random.default_rng(3)
T, N = 480, 200
beta = 0.05 * rng.standard_normal(N)  # a weak factor: small betas
mu = 1 + 2 * (0.3 * rng.standard_normal(N) + 2 * beta)  # loadings on a missing factor, related to them
factor = 4 * rng.standard_normal((T, 1))
returns = 0.6 * mu + (0.5 + factor) @ beta[None] + np.outer(4 * rng.standard_normal(T), mu)
returns += 5 * rng.standard_normal((T, N))
print(apt.fama_macbeth(returns, factor).conf_int("shanken")[-1])  # [1.59 5.44]: misses the true 0.5
print(apt.four_split(returns, factor).conf_int()[0])  # [-49.99 47.39]: the data cannot tell
```

With a weak factor the estimate has heavy tails, so read its interval rather than its point estimate. `res.std_errors()` need no knowledge of which factors are strong, and include the factors' long-run variance, with `lags`.

- **`n_missing`:** the number of missing factors, at most the number of factors. With `n_missing` equal to the number of factors, the estimates have heavy tails.
- **`proxy_weights`:** the matrix \(A\) that builds the proxy for the missing loadings, by default the first rows of the identity. The proxy is then made from the first factor (the first `n_missing` factors), so the results depend on the order of the columns of `factors`.
- **`bootstrap`:** `four_split(..., bootstrap=999)` adds percentile intervals with `conf_int("bootstrap")`, and `res.traded_premia_test()` to check traded factors against their means.

With strong factors and nothing missing, expect wider intervals than from `fama_macbeth`, because each beta uses only a quarter of the periods.

??? note "Details: how the estimator works"
    The periods are split into four consecutive blocks, with betas estimated in each. The difference between two blocks' betas is a proxy for the loadings on the missing factor. The betas of the other two blocks are instruments that remove the errors in both. The estimator averages the four rotations of the blocks.

??? note "Details: choosing `n_missing`"
    The paper of Anatolyev and Mikusheva (2022) takes the number as known. `pesaran_cd` tests whether the model's residuals are correlated across assets. `residual_factor_check` and `omitted_factor_check` measure how much common variation the factors leave, which helps decide whether one is missing.

    With `n_missing=0` there is no proxy. With a proxy where nothing is missing, the estimate is valid but much noisier.

    With `n_missing` equal to the number of factors the estimator is exactly identified. With one factor and none missing, 1% of simulated samples gave standard errors over 100 times the usual.

??? note "Details: the traded-premium test"
    `traded_premia_test()` tests, factor by factor, that a traded factor's premium equals its mean, with the bootstrap variance of the difference. The bootstrap resamples the periods.

    The paper's own test, with the first term of its covariance, is not offered. In simulations with a missing factor, at the 5% level, true premia were rejected this often ([validation](../validation/many-assets.md)):

    | Test | Rejections |
    |---|---|
    | the paper's | 24% to 62% |
    | bootstrap | 2% to 5% |

    When one of the four rotations in `res.block_premia` is far from the others, the instruments of the proxy are weak, as when `n_missing` is 1 but nothing is missing. The test can then reject while the premia's standard errors are wide, so compare with `n_missing=0`.

??? note "Details: coverage in simulations"
    Against `giglio_xiu`, 95% intervals for the true premium covered:

    | Setting | `giglio_xiu` | `four_split` |
    |---|---|---|
    | simulations with a missing factor | 95% to 96% | 73% to 93%, less often the larger the missing premium |
    | missing premium's t-statistic (Sharpe ratio times \(\sqrt T\)) about 5 | 95% to 96% | 79% to 89% |

    The second row is from `unstated_assumptions` ([validation](../validation/many-assets.md)).

    In the design of the code example, with 10,000 simulations per row unless noted (`four_split_coverage`):

    | Estimator | Coverage of 95% interval |
    |---|---|
    | `four_split` | 93.1% |
    | `fama_macbeth`, Shanken errors | 42.4% |
    | `fama_macbeth`, default errors, which are wider (2,000 samples) | 83% |

    In the paper's own design (100 portfolios, 504 months), `four_split` kept its coverage near 95% while the missing factor grew ([validation](../validation/many-assets.md)).

## Weak factors: `supervised_pca`

What if a factor moves only a few test assets? Principal components of all assets, as in `giglio_xiu`, lose such a weak factor in the noise, which biases related premia. Supervised PCA (Giglio, Xiu and Zhang 2025) looks among the assets that matter:

```python
res = apt.supervised_pca(portfolios, factors)  # both settings chosen by cross-validation
print(res)  # premia, robust standard errors, and how much of each factor the components explain
print(res.n_components, res.n_selected)
```

`res.rsquared` is each factor's share of variance that the components explain. A low value means the test assets barely hedge the factor, so its premium is that of a small part of it.

- **Factors:** they need not be traded and may be noisy, and the model may omit others. Together they should correlate with every latent factor: a weak factor unrelated to all of them is not found.
- **Test assets:** excess returns, preferably hundreds; 20 is only what the computation needs. A wide set matters more here than anywhere else in the package.
- **Settings:** left out, they are chosen by cross-validation. An extra component costs little; one too few brings the bias back.

??? note "Details: the algorithm and the cross-validation"
    Supervised PCA selects the `n_selected` test assets most correlated with the observable factors and takes their first principal component. It removes that component from every return and factor, and repeats `n_components` times.

    Cross-validation is three-fold and uses no random numbers. The fit is flat once every factor has been found, so aptests takes the fewest components within one standard error of the best. Giglio, Xiu and Zhang take the best.

??? note "Details: bias and size in simulations"
    The paper's design with a weak factor: 1,000 assets, 240 periods, errors with autocorrelation 0.8, 10,000 simulations. The weak factor's premium is 40 basis points. Its bias was -5 basis points, against -34 with ordinary principal components.

    Rejections by t-tests at the 5% level in that design:

    | Factor | Rejections |
    |---|---|
    | weak factor | 9.1% |
    | value | 7.0% |
    | market | 4.9% |
    | size | 5.5% |

    The weak factor and value tests over-reject somewhat. With errors that are not autocorrelated, all four are between 4.9% and 5.5% (see [How it is validated](../validation.md)).

## Does the model miss a factor? `omitted_factor_check`

An alpha test such as `grs` says that a model of traded factors fails, not why. `omitted_factor_check(test_assets, factors)` compares two Sharpe ratios, following Giglio, Xiu and Zhang (2025). If the model's factors span the stochastic discount factor (SDF), no portfolio of the test assets has a higher Sharpe ratio than the model's best portfolio.

```python
print(apt.omitted_factor_check(portfolios, factors, lags=3))
```

- **The latent factors' ratio is higher:** the test assets hold a premium that the model misses, if the test rejects that the two are equal.
- **The model's ratio is higher:** the test assets may have too little exposure to one of its factors, so you need a richer set. This is weak evidence alone, because estimation noise also lowers the latent factors' ratio.

The result from `omitted_factor_check` holds the Sharpe-ratio test in its `test` attribute. Keep in mind:

- Use `lags` if the returns may be autocorrelated.
- A model with few factors guides the extraction little, so the check can miss omitted factors.
- The model's ratio can be significantly higher even when the model is right.

??? note "Details: how the ratios are compared"
    In the first half of the sample, the check forms the model's optimal portfolio and that of the latent factors `supervised_pca` finds. It compares their Sharpe ratios in the second half.

    The authors compare the ratios by eye. aptests adds the Ledoit-Wolf `sharpe_test` of the difference, because half a sample gives noisy ratios. The test is two-sided, with a positive statistic when the latent factors' ratio is higher.

??? note "Details: detection in simulations"
    300 assets, 480 periods, one-sided 5% tests, 10,000 simulations (`omitted_factor_rates`):

    | Case | Latent factors' ratio significantly higher | Model's ratio significantly higher |
    |---|---|---|
    | model right | 0.9% | 27% |
    | model missed the weak factor | 42% | |

    With errors of autocorrelation 0.8, a right model was reported as missing a factor 14% of the time with `lags=0` and 5% with `lags=12`.

    With the market alone, missing three factors, the check found the omission 25% of the time.

## The Shanken correction, exactly

With full-sample betas, Shanken's (1992) covariance can be written in terms of the Fama-MacBeth one:

\[ \operatorname{Var}_{\text{Shanken}} = (1 + c)\operatorname{Var}_{\text{FM}} - c\,\frac{\Sigma_F^*}{T}, \qquad c = \hat\gamma_1' \Sigma_F^{-1} \hat\gamma_1, \]

where \(\Sigma_F^*\) is the factor covariance, bordered by zeros for the intercept.

!!! warning
    A version that circulates online adds \(\Sigma_F^*/T\) instead.

??? note "Details: how large the error is"
    Adding \(\Sigma_F^*/T\) counts the factor variance twice. It can overstate the factor-premium standard errors by up to \(\sqrt{2 + c}\), about 1.4 when \(c\) is small.

## Relation to linearmodels

Do the results match the linearmodels package? The estimates do; some standard errors differ by a small-sample factor.

- `linearmodels.asset_pricing.LinearFactorModel` with `risk_free=True` gives the same \(\hat\gamma\). Without it, the estimates equal `fama_macbeth(intercept=False)`.
- With `fit(debiased=False)` its standard errors equal `"misspecification_robust"`. By default (`debiased=True`) they are larger by the factor \(\sqrt{T/(T-K-1)}\).
- `linearmodels.panel.FamaMacBeth`, given estimated betas, gives the classic `"fama_macbeth"` errors (times \(\sqrt{T/(T-1)}\)). It is designed for regressors observed each period, such as firm characteristics.
- For characteristic regressions, aptests has [`characteristic_premia`](sorts.md#regressions-on-characteristics-characteristic_premia).
