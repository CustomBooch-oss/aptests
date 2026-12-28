# Coming from R or Stata

What to call in aptests in place of the R and Stata commands you know, with the numbers each gives on the same data. The R code below was run with R 4.6.1. The Stata figures are those printed in Stata's own manual: aptests was run on the manual's dataset, and Stata itself was not.

## Which function?

| Task | R | Stata | aptests |
|---|---|---|---|
| GRS test | `spantest::span_grs(f, r)`, `GRS.test::GRS.test(r, f)` | `estat grstest, finite` after `finregress capm` | `grs(r, f)` |
| The same with robust errors | by hand | `estat grstest` | `grs(r, f, robust=True, fixed_b=False)` |
| Alphas with Newey-West errors | `lm` and `sandwich::NeweyWest` | `newey` | `alphas(r, f, lags=4)` |
| Fama-MacBeth on factor betas | by hand | `finregress fmb` | `fama_macbeth(r, f)` |
| Shanken correction | by hand | `finregress fmb, shanken` | in the output of `fama_macbeth` |
| Fama-MacBeth on stock characteristics | `plm::pmg(..., model = "mg")`, periods as the groups | `xtfmb`, `asreg, fmb` | `characteristic_premia(returns, characteristics)` |
| Many assets, few periods | `spantest::span_py(f, r)` | | `pesaran_yamagata(r, f)` |
| Difference of two Sharpe ratios | `PeerPerformance::sharpeTesting` | | `sharpe_test(x, y)` |

`r` holds the excess returns of the test assets and `f` the factors, one row per period.

**Four things that differ:**

- **The order of the arguments.** aptests takes the test assets first and the factors second. spantest takes the factors first, and the wrong order gives a wrong answer without an error.
- **Dates.** aptests matches rows by position. Put two tables on the same dates with `align` first, as `merge` would.
- **Timing of characteristics.** `characteristic_premia` pairs the characteristics of one month with the returns of the next. With `pmg`, lag them yourself first. The estimates are then equal.
- **Units.** Decimals or percent both work, if the assets and the factors have the same. Kenneth French's files are in percent.

## R: the same numbers

Both languages read the same two files:

```python
import numpy as np
import aptests as apt

rng = np.random.default_rng(0)
factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((240, 10))
portfolios[:, 0] += 0.003
np.savetxt("portfolios.csv", portfolios, delimiter=",", fmt="%.17g")
np.savetxt("factors.csv", factors, delimiter=",", fmt="%.17g")
```

```r
r <- as.matrix(read.csv("portfolios.csv", header = FALSE))
f <- as.matrix(read.csv("factors.csv", header = FALSE))
```

### GRS test

```r
spantest::span_grs(f, r)   # factors first: stat 1.0923335243, pval 0.3689180481
```

```python
test = apt.grs(portfolios, factors)
print(test.statistic, test.pvalue)  # 1.0923335243  0.3689180481
```

**If you used `GRS.test`:** the package was taken off CRAN, but its last version (1.2) still runs. On these data it gives 1.0925198, not 1.0923335. It divides the factors' covariance by T - 1, where the exact F distribution needs T. The gap shrinks as the sample grows and rarely changes a conclusion.

### Alphas with Newey-West standard errors

```r
fit <- lm(r[, 1] ~ f)
v <- sandwich::NeweyWest(fit, lag = 4, prewhite = FALSE, adjust = FALSE)
coef(fit)[1] / sqrt(v[1, 1])   # t = 1.614815652
```

```python
print(apt.alphas(portfolios, factors, lags=4).tstats("robust")[0])  # 1.614815652
```

`prewhite = FALSE` matters: R prewhitens by default and aptests does not.

### Fama-MacBeth

```r
betas <- t(coef(lm(r ~ f)))[, -1]                                 # step 1
slopes <- t(apply(r, 1, function(x) coef(lm(x ~ betas))))         # step 2, one row per period
colMeans(slopes)                          # 0.001587882 0.003186840 0.003602090 0.004174072
apply(slopes, 2, sd) / sqrt(nrow(slopes)) # 0.002126115 0.002979798 0.003138313 0.002809342
```

```python
result = apt.fama_macbeth(portfolios, factors)
print(result.risk_premia)  # 0.001587882 0.003186840 0.003602090 0.004174072
print(result.std_errors("fama_macbeth"))  # 0.002121681 0.002973583 0.003131768 0.002803483
```

The estimates are equal. The standard errors differ by the factor \(\sqrt{(T-1)/T}\), 0.2% here, because R's `sd` divides by T - 1 and aptests by T, as Stata does unless told `dfk`.

## Stata: the numbers in its manual

Newer versions of Stata (StataNow) have `finregress capm` and `finregress fmb`. Their manual entries ([GRS test](https://www.stata.com/manuals/finfinregresscapmpostestimation.pdf), [Fama-MacBeth](https://www.stata.com/manuals/finfinregressfmb.pdf)) work through a dataset of fictional stocks. aptests gives the same figures to every digit printed there:

| Manual example | Stata prints | aptests |
|---|---|---|
| `estat grstest, finite` | F(5, 773) = 1.321, p = 0.2532 | `grs(r, f)`: 1.321, 0.2532 |
| `estat grstest` | chi2(5) = 6.662, p = 0.2470 | `grs(r, f, robust=True, fixed_b=False)`: 6.662, 0.2470 |
| `finregress fmb`, market | .1875542 (.1264035) | `fama_macbeth(r, f)`: 0.1875542 (0.1264035) |
| `finregress fmb`, market and volatility | .0239579 (.1315547), 1.384656 (.3671927) | 0.0239579 (0.1315547), 1.384656 (0.3671927) |

Standard errors are in brackets; Stata's default is the `fama_macbeth` column of aptests. To repeat the comparison in Python:

```
import numpy as np
import pandas as pd
import aptests as apt

data = pd.read_stata("https://www.stata-press.com/data/r19/finex.dta").set_index("datem")
log_returns = lambda prices: 100 * np.log(prices.astype(float)).diff().iloc[1:]
stocks, market = log_returns(data.loc[:, "acme":"tks"]), log_returns(data[["sp500"]])
rate = (100 * np.log(1 + data["fedfunds"].astype(float) / 100) / 12).iloc[1:]

print(apt.grs(stocks.loc[:, "acme":"tyr"].sub(rate, axis=0), market.sub(rate, axis=0)))
print(apt.fama_macbeth(stocks, market))
```

The older user-written commands (`grstest`, `grstest2`, `grsftest`, `xtfmb` and `asreg`) were not compared.

## What aptests adds

Standard errors that allow for a model that is wrong, tests for [useless factors](how-to/useless-factor.md), and comparisons of models: [which test do I need?](choosing-a-test.md) lists everything. Start with [the GRS test](how-to/grs-test-python.md) or [Fama-MacBeth](how-to/fama-macbeth-python.md) in Python.
