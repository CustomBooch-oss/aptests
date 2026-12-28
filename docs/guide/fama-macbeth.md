# Fama-MacBeth and standard errors

`fama_macbeth` estimates factor risk premia with the two-pass cross-sectional regression:

1. **First pass.** Regress each test asset on the factors over the full sample to get betas \(\hat B\).
2. **Second pass.** Regress mean returns on the betas: \(\hat\gamma = (X'WX)^{-1}X'W\bar R\), with \(X = [\mathbf 1, \hat B]\).

Fama and MacBeth (1973) run the second pass every period and average. With full-sample betas this gives exactly the same \(\hat\gamma\), so aptests computes it in one step.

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

Before reading the premia, check two things:

- **Are they identified?** A useless factor can look priced. See [Useless factors and identification](identification.md).
- **Does the model leave out a factor?** If you think so, use [`giglio_xiu`](#omitted-factors-giglio_xiu) with many test assets. When a missing factor is priced and its loadings are related to the betas, the premia are biased, and no standard error repairs that.

For regressions on characteristics that you observe, such as size, instead of betas, use [`characteristic_premia`](sorts.md).

## The four standard errors

| `kind` | Accounts for estimated betas | Heteroskedasticity / autocorrelation | Valid if the model misprices the assets |
|---|---|---|---|
| `"fama_macbeth"` | no | heteroskedasticity, through the time series of estimates; no autocorrelation | no |
| `"shanken"` | yes (Shanken 1992) | no (i.i.d. homoskedastic) | no |
| `"robust"` | yes | yes (`lags` for Newey-West) | no |
| `"misspecification_robust"` | yes | yes | **yes** (Kan, Robotti and Shanken 2013) |

**Which to report.** That a model prices the assets exactly is a strong assumption. Without it, only the misspecification-robust errors are valid. Report them, and show the others alongside if a conclusion depends on the choice.

!!! warning "Robust to misspecification does not mean unbiased"
    These errors are right for the premia *of the model as given*. They do not move the estimates towards the true premia when a priced factor is missing. In 2,000 simulations with a missing factor whose loadings are related to the betas (100 assets, T = 600, true premium 0.20% a month), `fama_macbeth` gave 0.50% on average and its 95% interval held the truth 61% of the time; `giglio_xiu` gave 0.21% and 95% (`missing_factor_rates`).

    The printed result warns when the residuals share a factor that stands out (`res.missing_factor`). In the same simulations the warning came in at most 1.5% of samples with nothing missing, also with volatility that moves in common or autocorrelated residuals. It found a missing factor in 96% to 100% of samples with 25 assets or more, but only in 53% to 87% with ten, and a weak one with 25 assets in 14% to 83%. So no warning is no proof.

    Expect it on real data: Kenneth French's 25 size and book-to-market portfolios, his 100 and his ten momentum portfolios all set it off with the CAPM, the three- and the five-factor model; his 17 industries do not.

On the Fama-French 25 portfolios with the three-factor model, the market premium has t = −2.07 with the classic errors and −1.92 once misspecification is allowed (see the [example](../fama-french.md)). With GLS weights and real mispricing, the errors that assume a correct model can be far too small.

## Options

- `weighting="gls"` uses \(W = \hat V_R^{-1}\), the inverse sample covariance of returns. GLS estimates are more efficient when the model is right and more sensitive to misspecification. The robust errors account for \(W\) being estimated.
- `intercept=False` drops the zero-beta rate. Use it with excess returns when the model implies a zero intercept.
- `lags` sets Newey-West lags for the two robust covariances: a number, `"auto"` or `"andrews"` (see [below](#choosing-the-lags)).
- `unbalanced=True` is for test assets with missing returns (see [below](#assets-with-missing-returns-unbalancedtrue)).
- `bootstrap=999` (with an `rng`) re-estimates the premia on 999 resamples of the periods, returns and factors together (in blocks of `lags + 1`), as Burnside (2011) does. It adds a fifth standard-error type, `"bootstrap"`, and `res.conf_int("bootstrap")` gives percentile intervals; the draws are in `res.bootstrap_draws`. In 10,000 simulations with one non-traded factor and ten assets, the 95% percentile intervals with 999 draws covered the true premium 95.6% of the time with \(T = 120\) and 94.5% with \(T = 600\) (`bootstrap_coverage` in `scripts/validation.py`).

## Choosing the lags

Every function with `lags` takes the same values:

| `lags` | What it does |
|---|---|
| `0` (default) | robust to heteroskedasticity, not to autocorrelation |
| a number | Newey-West with that many lags |
| `"auto"` | Newey-West with the number of lags chosen by the Newey and West (1994) rule, as R's `sandwich::bwNeweyWest` does without prewhitening, except that a negative estimate of the long-run variance gives 0 lags; the result's `lags` holds the number. The rule adds up the columns of the moments (each estimate's influence function, period by period), each first divided by its root mean square, so that the number does not depend on units. In tests of several assets or factors it can still change with their signs, and with which asset is subtracted from the others where a test uses differences; pass a number for a result that does not. With `bootstrap`, the block length instead, by Politis and White (2004) as corrected by Patton, Politis and White (2009) |
| `"llsw"` | Newey-West with \(1.3\sqrt T - 1\) lags, rounded (19 at T = 240), the bandwidth Lazarus, Lewis, Stock and Watson (2018) recommend together with `fixed_b=True` |
| `"andrews"` | a first-order vector autoregression takes out most of the autocorrelation (prewhitening), and the quadratic-spectral kernel with Andrews' (1991) automatic bandwidth handles the rest (Andrews and Monahan 1992); equal to R's `sandwich::lrvar(type = "Andrews", adjust = FALSE)` on moments of the same size. It can change a little with the order of the assets where a test uses differences, and it is not the same with time reversed |

Newey-West standard errors are too small when the autocorrelation is strong. In simulations with ten assets, 600 months and residuals with first-order autocorrelation 0.5, t-tests of a true zero alpha rejected this often at the 5% level (10,000 samples):

| `lags=0` | `lags=4` | `lags="auto"` | `lags="andrews"` |
|---|---|---|---|
| 25.8% | 9.6% | 7.5% | 5.5% |

`"andrews"` fits an autoregression to all the moments of a test, so it needs more than twice as many periods as moments and raises an error otherwise. No choice of lags repairs a joint test of many assets in a short sample: the robust `grs` with its chi-square p-values still rejected 12% of the time in this design, and 49% with 120 months. 

`"andrews"` has no fixed-b p-value, so a joint test with it uses the chi-square one. With 240 months, one factor and residuals without autocorrelation, the robust `grs` with `"andrews"` rejected a true model 8% of the time with 5 assets, 12% with 10 and 42% with 25, against 5% to 6% with `"auto"` and `"llsw"` (2,000 samples each). With an autocorrelation of 0.5 and 10 assets it was 26%, 18% with `"auto"` and 13% with `"llsw"`; with 25 assets all three rejected over 40%. Use `"andrews"` for t-tests and `"llsw"` for joint tests, with few assets.

`"andrews"` does not work with `bootstrap`, which needs a number: its blocks are `lags + 1` periods long. With `bootstrap`, `"auto"` chooses that number from the series the bootstrap resamples (returns and factors, or the residuals for the wild bootstrap of `beta_test` and `rank_test`), by the rule of Politis and White (2004) as corrected by Patton, Politis and White (2009), the longest over the series; the same lags then enter the statistic. It equals `b.star(round = TRUE)` of the R package np on 35 series.

Too many lags make p-values too small even without autocorrelation, because the p-values assume that the number of lags is small relative to T (Kiefer and Vogelsang 2005 give critical values for when it is not). With independent residuals and 240 months, a 5% t-test of a true zero alpha rejected this often (10,000 samples, `lag_size`):

| `lags` | 0 | 4 | 12 | 24 | 60 | 120 | 239 |
|---|---|---|---|---|---|---|---|
| rejected | 5.2% | 5.7% | 6.7% | 8.4% | 13.2% | 21.2% | 33.6% |

The automatic choices grow slowly with T and pick few lags when the autocorrelation is weak. Choose a number by hand only for a known reason, such as overlapping returns over \(h\) periods, which need \(h - 1\).

The fixed-b distribution of Kiefer and Vogelsang (2005) allows for the lags used where the normal or chi-square one does not. The test functions (`grs(robust=True)`, `csrt(robust=True)`, `sdf_gmm`, `sharpe_test`, `traded_premia_test` and others) use it by default, except with `lags="andrews"`, and `fixed_b=False` turns it off; the `pvalues`, `conf_int` and `wald_test` of a result take `fixed_b=True`. With it many lags no longer make them too small. The distribution is simulated, with 10,000 draws that are the same in every call, so a p-value near 5% is accurate to about half a point. With more than 1,000 periods, few lags and about 100 restrictions it is also a little too large (5.4% for a true 5.0%, 52% for 50%); with 40 it is not. In the design above (`fixed_b_rates`, 10,000 samples), the 5% t-tests rejected 4.9% to 5.0% of the time at every number of lags from 0 to 120, and the robust GRS of five assets 5.0% to 5.1% with 4 and 24 lags (8.2% and 26.1% without). With AR(1) residuals of 0.5 they rejected 5.5% to 6.4% with 12 to 120 lags (8.4% to 21.9% without). Fixed-b does not repair too few lags: with 0 or 4 lags, or `"auto"` (7.9%), the residuals' autocorrelation is still left out. `lags="llsw"` (19 lags at T = 240) with `fixed_b=True` rejected 4.9% with independent and 5.9% with AR(1) residuals, with power 27%. It costs power: with every alpha 0.3% a month, the t-tests rejected 29% with 12 lags and 21% with 120, against 34% and 50% for the over-sized usual tests.

```python
res = apt.alphas(portfolios, factors, lags=24)
res.pvalues("robust", fixed_b=True)
apt.grs(portfolios[:, :5], factors, robust=True, lags=24)  # fixed-b by default
```

## Assets with missing returns: `unbalanced=True`

By default every asset must have a return in every period, and `dropna=True` drops the periods in which any is missing. With stocks, or portfolios that start at different dates, that can leave very little. `unbalanced=True` uses every return there is:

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
2. Each period has its own cross-sectional regression, on the assets with a return in that period.
3. The premia are the averages of the per-period estimates, and their standard error comes from how those estimates vary over time, with `lags` if given.

What to know before using it:

- The only standard error is `"fama_macbeth"`. It ignores that the betas are estimated; the Shanken and misspecification-robust formulas are derived for complete panels.
- Betas from short histories are noisy, which pulls the premia towards zero. Leave out assets with few returns first (two years or more of monthly data is a common rule).
- Every period counts the same, however few assets it has. A period with too few to identify the premia is left out and counted in `res.n_dropped`.
- Missing must mean missing at random. A stock that disappears because it failed needs its delisting return.

In 10,000 simulated samples in which half of 25 assets start in the middle and 5% of the other returns are missing, a true premium was rejected 4.5% to 5.0% of the time at the 5% level.

## Do a few assets drive the result? `leave_out`

`leave_out(test_assets, factors)` repeats the regression without each test asset in turn, or without each group of assets that `groups` names:

```python
table = apt.leave_out(stocks[120:, 1::4], two_factors[120:], dropna=True)
print(table.to_frame())
print(apt.leave_out(stocks[120:, 1::4], two_factors[120:], groups={"first two": [0, 1]}, dropna=True))
```

On Kenneth French's 25 size/book-to-market portfolios (1963-2023) the OLS \(R^2\) of the three-factor model is 0.63. Without the small-growth portfolio alone it is 0.75, and without any other single portfolio it is between 0.58 and 0.69. `left_out` holds the full result of each regression. This is a description: choosing the assets after looking at the table invalidates the standard errors of what remains.

## How precise is the R-squared?

`res.rsquared_std_error` is the standard error of the cross-sectional \(R^2\) from Kan, Robotti and Shanken (2013), valid when the model is misspecified. It is usually large: on Kenneth French's 25 size/book-to-market portfolios (1963-2023, `lags=3`) the OLS \(R^2\) of the three-factor model is 0.63 with a standard error of 0.16, and the five-factor model's 0.75 has 0.12. Lewellen, Nagel and Shanken (2010) make the same point: a high sample \(R^2\) on these portfolios says little. To compare two models' \(R^2\), use [`rsquared_test`](model-comparison.md).

`rsquared_value_test(test_assets, factors, null="one")` tests that the OLS \(R^2\) is 1 (the model prices the assets exactly), and `null="zero"` that it is 0 (the factors explain none of the cross-section), as in Kan, Robotti and Shanken (2013). Their statistics, \(T(1 - \hat R^2)\) and \(T\hat R^2\), converge to weighted sums of \(\chi^2_1\) variables, and the p-values come from `weighted_chi2_sf`. Both are robust to heteroskedasticity and, with `lags`, autocorrelation, and both apply to the OLS regression with an intercept. In 10,000 simulations with \(N = 10\) and one factor, they rejected a true null 4.3% to 5.0% of the time at the 5% level with \(T = 240\) and \(T = 600\) (`rsquared_value_size`). On French's 25 portfolios the three-factor model's \(R^2\) is significantly below 1 (p = 3e-5) and above 0 (p = 0.04), with `lags=3`.

## Is a high R-squared real? `residual_factor_check`

Kleibergen and Zhan (2015) show that when the factors are only weakly correlated with the true factors, the factor structure they miss stays in the first-pass residuals, and the OLS cross-sectional \(R^2\) converges to a random variable that can be large even for useless factors. Their check is the share of the residual variation in the largest principal components:

```python
chk = apt.residual_factor_check(portfolios, factors)  # n_components=3
print(chk.share, chk.raw_share)  # residuals, and the demeaned returns themselves
print(chk.summary())
```

`share` is \((\lambda_1 + \lambda_2 + \lambda_3) / (\lambda_1 + \dots + \lambda_N)\) for the eigenvalues of the residual covariance; `raw_share` is the same for the returns. A residual share near the returns' share means the factors explain little of the factor structure, so a high \(R^2\) is no evidence for the model; for 25 portfolios Kleibergen and Zhan suggest that a share of about 0.5-0.6 or less lets the \(R^2\) be read at face value. It is a descriptive statistic, not a test. On French's 25 portfolios (1963-2023) the three largest components hold 93% of the returns' variation, 79% of the residual variation with the market alone and 43% with the three Fama-French factors (Kleibergen and Zhan report 82% and 38% for 1952-2001).

In 10,000 simulations in their design (25 assets, T = 141, three priced factors), the median residual share was 77%, 57% and 35% with one, two and three true factors, and 94%, the returns' own share, with one to three useless factors, while the median \(R^2\) with three useless factors (0.43) exceeded that with one true factor (0.05).

## Does a traded factor price itself? `traded_premia_test`

A traded factor is itself a portfolio, so its premium should equal its mean excess return. Lewellen, Nagel and Shanken (2010) make this one of their prescriptions: a model whose market premium is far from the mean market return is suspect, however high its \(R^2\). `traded_premia_test(test_assets, factors)` tests \(\gamma_k = E[f_k]\) for each factor, with the misspecification-robust variance (and `lags`). Read only the results for traded factors, and consider including the factors among the test assets, as they recommend. In simulations with \(T = 600\) it rejected a true null 5% of the time at the 5% level.

## Are all the premia zero? `wald_test`

`res.wald_test(kind)` is the Wald test that all the factors' premia are zero, \(\gamma_1 = 0\), with any of the four covariances (by default the misspecification-robust one): \(\hat\gamma_1' \hat V^{-1} \hat\gamma_1 \sim \chi^2_K\). With one factor it is the squared t-statistic.

## Are the pricing errors zero? `csrt`

`csrt(test_assets, factors)` is Shanken's (1985) cross-sectional regression test of the null that the model prices the test assets exactly. It uses the OLS pricing errors in the \(N - P\) dimensions orthogonal to \([\mathbf 1, \hat B]\), with a correction for estimated betas, and by default Shanken's finite-sample \(F(N - P, T - N + 1)\) approximation for normal returns. **The statistic is not quite his**: he divides by \(1 + c\) and the residual covariance, which assumes errors of constant variance, while `csrt` estimates the covariance of the pricing errors from the periods themselves, as Kan, Robotti and Shanken (2013) do. In long samples with constant variance the two agree. With volatility that changes they differ: 2.47 against 2.18 in one simulated sample of 600 months. `csrt(..., robust=True, lags=...)` is the version of Kan, Robotti and Shanken (2013), robust to heteroskedasticity and autocorrelation, with a fixed-b p-value (5.9% with \(T = 120\), \(N = 25\)). Their \(\chi^2(N - P)\) p-value, `fixed_b=False`, over-rejects in short samples and with many assets (at the 5% level, 7.7% with \(T = 120\), \(N = 10\), 24.8% with \(T = 120\), \(N = 25\) and 7.2% with \(T = 600\), \(N = 25\)), where the F version rejected 4.9%, 5.7% and 4.8% (`alpha_and_beta_rates`). Unlike GRS it also applies to non-traded factors. On French's 25 portfolios it rejects the CAPM, the three-factor and the five-factor models (p = 6e-7, 1e-5 and 0.002).

## Omitted factors: `giglio_xiu`

A two-pass premium is biased when the model leaves out factors that the test assets load on, and when the factor is measured with noise. `giglio_xiu(test_assets, factors)` is the three-pass estimator of Giglio and Xiu (2021), which avoids both: it extracts latent factors from the test assets by principal components, estimates their premia by a cross-sectional regression, and maps them to the observable factors by a time-series regression. The number of latent factors is chosen by their criterion (`res.n_components`), or set with `n_components`. It needs a large cross-section of test assets, at least 20 and preferably hundreds; there may be more of them than periods. `res.std_errors()` are the standard errors of their Theorem 4, with `lags` Newey-West lags.

In 10,000 simulations with 100 assets on three latent factors and one observed factor that proxies two of them with noise (T = 600, premium 0.45%), the 95% intervals covered the true premium 95.6% of the time. The bias was -0.9 basis points, against +2.5 for Fama-MacBeth on the observed factor, which leaves out the third factor (`giglio_xiu_coverage`). With T = 120 the interval still covered 95.6%. The zero-beta rate (`const`) is less reliable in short samples: its interval covered 94.5% with T = 600 and 92.7% with T = 120, where it was too high by 4 basis points on average, a third of its standard deviation.

## Weak and missing factors together: `four_split`

`four_split` needs excess returns: it has no zero-beta rate, and one that is not zero goes into the premia. When a factor is weak (small betas) and the errors share a strong factor that the model leaves out, the two-pass premium is not even consistent, and its t-statistics are not normal (Anatolyev and Mikusheva 2022). Their four-split estimator splits the periods into four consecutive blocks and estimates the betas in each. The difference between two blocks' betas is a proxy for the loadings on the missing factor, and the betas of the other two blocks are instruments that remove the errors in both. It averages the four rotations of the blocks.

**If the missing factor may earn a premium, use `giglio_xiu` instead.** `four_split` removes the missing factor's movements but not a large premium of its own, which then biases the others. The two can therefore disagree. If the missing factors move many of the test assets, believe `giglio_xiu`: in simulations its 95% intervals covered the true premium 95% to 96% of the time, and those of `four_split` 73% to 93%, less often the larger the missing premium.

!!! warning "A missing factor with a large premium"
    The estimator removes the missing factor's movements, not a large premium of its own. When the t-statistic of that premium (Sharpe ratio times \(\sqrt T\)) is about 5, its 95% intervals cover the true premium 79% to 89% of the time, against 95% to 96% for `giglio_xiu` (`unstated_assumptions`, [validation](../validation/many-assets.md)). If the factor you leave out may be priced, use `giglio_xiu`.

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

- **`n_missing`:** the number of missing factors, at most the number of factors (the paper takes it as known). `pesaran_cd` tests whether the residuals of the model are correlated across assets, and `residual_factor_check` and `omitted_factor_check` measure how much common variation the factors leave, which helps to decide whether one is missing. With `n_missing=0` there is no proxy; with a proxy where nothing is missing, the estimate is valid but much noisier. With `n_missing` equal to the number of factors the estimator is exactly identified and its estimates have heavy tails: with one factor and none missing, 1% of simulated samples gave standard errors over 100 times the usual.
- **`proxy_weights`:** the matrix \(A\) that turns the beta differences into the proxy, by default the first rows of the identity.
- **Standard errors:** `res.std_errors()` need no knowledge of which factors are strong, and include the factors' long-run variance, with `lags`. With a weak factor the estimate has heavy tails, so read its interval rather than its point estimate.
- **`bootstrap` and `res.traded_premia_test()`:** `four_split(..., bootstrap=999)` re-estimates the premia on resamples of the periods, and `traded_premia_test()` then tests, factor by factor, that a traded factor's premium equals its mean, with the bootstrap variance of the difference. The paper's own test of this, with the first term of its covariance, is not offered: in simulations with a missing factor it rejected true premia 24% to 62% of the time at the 5% level, and the bootstrap test 2% to 5% ([validation](../validation/many-assets.md)). `conf_int("bootstrap")` gives percentile intervals of the premia. When one of the four rotations in `res.block_premia` is far from the others, the instruments of the proxy are weak, as when `n_missing` is 1 but nothing is missing: the test can then reject while the standard errors of the premia are wide, so compare the result with `n_missing=0`.

Each beta uses a quarter of the periods, so with strong factors and nothing missing the intervals are wider than those of `fama_macbeth`. In 10,000 simulations of the design above, the 95% intervals of `four_split` covered the true premium 93.1% of the time and those of `fama_macbeth` 42.4% (`four_split_coverage`). In the paper's own design (100 portfolios, 504 months) it kept its coverage near 95% while the missing factor grew ([validation](../validation/many-assets.md)).

## Weak factors: `supervised_pca`

Principal components of all the test assets, as in `giglio_xiu`, find the factors that move most assets. A weak factor, which only a few of them load on, is lost in the noise, and the premia of the factors related to it are biased. Supervised PCA (Giglio, Xiu and Zhang 2025) looks for it among the assets that matter: it selects the `n_selected` test assets most correlated with the observable factors, takes their first principal component, removes that component from every return and factor, and repeats `n_components` times.

```python
res = apt.supervised_pca(portfolios, factors)  # both settings chosen by cross-validation
print(res)  # premia, robust standard errors, and how much of each factor the components explain
print(res.n_components, res.n_selected)
```

- **Factors:** they need not be traded and may be measured with noise, and the model may omit others. Between them they should be correlated with every latent factor: a weak factor unrelated to all of them is not found.
- **Test assets:** excess returns, preferably hundreds; 20 is only what the computation needs. A wide set matters more here than anywhere else in the package.
- **Settings:** left out, they are chosen by three-fold cross-validation, without random numbers. The fit is flat once every factor has been found, so aptests takes the fewest components within one standard error of the best; Giglio, Xiu and Zhang take the best. An extra component costs little; one too few brings the bias back.
- **`res.rsquared`:** each factor's share of variance that the components explain. A low value means that the test assets barely hedge the factor, so its premium is the premium of a small part of it.

In 10,000 simulations in the paper's design with a weak factor (1,000 assets, 240 periods, errors with autocorrelation 0.8), the bias of the weak factor's premium of 40 basis points was -5 basis points, against -34 with ordinary principal components. The t-tests of the weak factor and of value over-reject somewhat there, 9.1% and 7.0% at the 5% level, and those of the market and size do not (4.9% and 5.5%). With errors that are not autocorrelated, all four are between 4.9% and 5.5% (see [How it is validated](../validation.md)).

## Does the model miss a factor? `omitted_factor_check`

An alpha test such as `grs` says that a model of traded factors fails, not why. Giglio, Xiu and Zhang (2025) compare two Sharpe ratios. If the model's factors span the SDF, no portfolio of the test assets beats the model's best portfolio. `omitted_factor_check(test_assets, factors)` forms two portfolios in the first half of the sample, the model's optimal portfolio and that of the latent factors `supervised_pca` finds, and compares their Sharpe ratios in the second half:

```python
print(apt.omitted_factor_check(portfolios, factors, lags=3))
```

- **The latent factors' ratio is higher:** the test assets hold a premium that the model misses, if the test rejects that the two are equal.
- **The model's ratio is higher:** the test assets may have too little exposure to one of its factors, so a richer set is needed. This is weak evidence alone, because estimation noise also lowers the latent factors' ratio.

The authors compare the ratios by eye. aptests adds the Ledoit-Wolf `sharpe_test` of the difference as `res.test` (two-sided, positive statistic when the latent factors' ratio is higher), because half a sample gives noisy ratios. Use `lags` if the returns may be autocorrelated.

In 10,000 simulations with 300 assets and 480 periods (`omitted_factor_rates`), the latent factors' ratio was significantly higher (one-sided, 5%) in 0.9% of the samples when the model was right and in 42% when it missed the weak factor. The model's ratio was significantly higher in 27% of the samples although the model was right. With errors of autocorrelation 0.8 a right model was reported as missing a factor 14% of the time with `lags=0` and 5% with `lags=12`. A model with few factors guides the extraction little: with the market alone, missing three factors, the check found it 25% of the time.

## The Shanken correction, exactly

With full-sample betas, Shanken's (1992) covariance can be written in terms of the Fama-MacBeth one:

\[ \operatorname{Var}_{\text{Shanken}} = (1 + c)\operatorname{Var}_{\text{FM}} - c\,\frac{\Sigma_F^*}{T}, \qquad c = \hat\gamma_1' \Sigma_F^{-1} \hat\gamma_1, \]

where \(\Sigma_F^*\) is the factor covariance, bordered by zeros for the intercept. A version that circulates online adds \(\Sigma_F^*/T\) instead. That counts the factor variance twice and can overstate the factor-premium standard errors by up to \(\sqrt{2 + c}\), about 1.4 when \(c\) is small.

## Relation to linearmodels

- `linearmodels.asset_pricing.LinearFactorModel` gives the same \(\hat\gamma\) with `risk_free=True`, or without it the same as `fama_macbeth(intercept=False)`. With `fit(debiased=False)` its standard errors equal `"misspecification_robust"`; by default (`debiased=True`) they are larger by the factor \(\sqrt{T/(T-K-1)}\).
- `linearmodels.panel.FamaMacBeth`, given estimated betas, gives the classic `"fama_macbeth"` errors (times \(\sqrt{T/(T-1)}\)). It is designed for regressors observed each period, such as firm characteristics; for those aptests has [`characteristic_premia`](sorts.md#regressions-on-characteristics-characteristic_premia).
