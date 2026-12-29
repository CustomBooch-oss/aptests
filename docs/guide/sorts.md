# Portfolio sorts and stock characteristics

![Portfolios sorted on a characteristic, with rising mean returns](../images/ideas/portfolio-sorts.svg){ .idea }

Does a stock characteristic, such as size or past return, predict returns? The two standard answers are to sort stocks into portfolios and compare their mean returns, and to regress returns on the characteristic period by period. `sort_portfolios` and `characteristic_premia` do these from stock data, and `monotonicity_test` tests whether mean returns rise steadily across the sorted portfolios.

```python
import numpy as np
import aptests as apt

rng = np.random.default_rng(1)
T, N = 240, 500  # months, stocks
signal = rng.standard_normal((T, N))
other = 0.5 * signal + rng.standard_normal((T, N))  # correlated with the signal, no premium of its own
size = np.exp(rng.standard_normal((T, N)))
returns = 0.01 + 0.1 * rng.standard_normal((T, N))
returns[1:] += 0.004 * signal[:-1]  # this month's signal predicts next month's return

portfolios = apt.sort_portfolios(returns, signal, n_portfolios=5, market_values=size)
print(portfolios.mean(axis=0).round(4))  # from the lowest to the highest signal
```

Row t of the characteristic must be known at the end of period t. It sorts the stocks whose returns of period t + 1 the portfolio earns, so there is one period fewer in the result. With arrays, its first row is therefore the second period: pair it with `factors[1:]`. Frames give a result with dates, for `align`. Accounting data are known months after the period they describe: shift them before the call. Long pandas or Polars frames with one row per stock and date work as in [`characteristic_portfolios`](characteristics.md#from-stocks-to-portfolios-characteristic_portfolios). A month missing from both frames is skipped, so the next month's returns are sorted on a characteristic two months old: check that no month is missing.

!!! warning "Data in which each return already stands beside the characteristic known before it"
    Many files hold, in the row of a month, the stock's return in that month and characteristics known before the month began. Passed as they are, the functions match them one month too late, and a signal that changes fast seems to predict little. Move the characteristics back one month first, as below.

```python
import pandas as pd

months = pd.period_range("2005-02", periods=T - 1, freq="M")
rows = pd.MultiIndex.from_product([months, range(N)], names=["date", "stock"])
known_before = {"ret": returns[1:].ravel(), "signal": signal[:-1].ravel()}  # the signal of the month before
stocks = pd.DataFrame(known_before, index=rows).reset_index()

ret, known = stocks[["date", "stock", "ret"]], stocks[["date", "stock", "signal"]]
late = apt.characteristic_premia(ret, known, asset="stock")
right = apt.characteristic_premia(ret, known.assign(date=known["date"] - 1), asset="stock")
print(late.premia[1].round(4), right.premia[1].round(4))  # 0.0002 0.004: the truth is 0.004
```

## Choices in a sort: `sort_portfolios`

- **Weights.** Equal weights by default, or `market_values`. Equal weights give the many tiny stocks, which are costly to trade, most of the say.
- **Breakpoints.** By default they split all the stocks into groups of equal number. Fama and French take them from NYSE stocks only: pass `breakpoint_stocks`, true for those stocks.
- **Ties.** A stock exactly at a breakpoint goes to the lower group. A characteristic with many equal values (zero dividends) can leave a group empty, which is an error, not a missing return.
- **Delisting.** A stock without a return in the next period is left out. Include delisting returns, or failures will be missing from the portfolio that held them.

The portfolios are test assets or factors for the other functions. The long-short return is the last column minus the first:

```python
long_short = portfolios[:, -1] - portfolios[:, 0]
print(apt.sharpe_ratio(long_short))
```

## Do mean returns rise at every step? `monotonicity_test`

The long-short test looks at the two extreme portfolios only, and one unusual portfolio can decide it. `monotonicity_test` looks at the whole pattern. With \(\Delta_i\) the mean return of portfolio \(i + 1\) less that of portfolio \(i\), the statistic is the smallest t-statistic of the steps, \(J = \min_i \hat\Delta_i / s_i\):

```python
print(apt.monotonicity_test(portfolios, rng=0))
```

A small p-value is evidence *for* a rise at every step. The default is the conservative test of Romano and Wolf (2013), whose null is that at least one step is flat or falls. It rejects only when every step is clear on its own, so it needs long samples and few portfolios.

`method="patton_timmermann"` is the original test of Patton and Timmermann (2010). It takes its p-value from portfolios whose means are all equal, which is not the hardest case: when most steps are steep and one is flat, it finds a "monotonic" relation far too often. Romano and Wolf advise against it unless the relation is known to rise everywhere or nowhere. The first two rows of each block are true nulls. Rejection rates at 5%, with 480 months:

| Portfolios | Mean returns | Default | `"patton_timmermann"` |
| :--- | :--- | ---: | ---: |
| 5 | equal | 0.0% | 5.1% |
| 5 | one flat step, the others 1% a month | 4.3% | 60.8% |
| 5 | 0.2% a month higher at every step | 6.7% | 96.2% |
| 5 | 0.4% higher | 96.5% | 100.0% |
| 10 | equal | 0.0% | 4.9% |
| 10 | one flat step, the others 1% | 3.9% | 77.5% |
| 10 | 0.2% higher at every step | 0.0% | 97.7% |
| 10 | 0.4% higher | 91.4% | 100.0% |

Use `lags` when returns are autocorrelated.

## Regressions on characteristics: `characteristic_premia`

Sorts handle one or two characteristics. To hold several fixed at once, regress the returns of each period on the characteristics of the period before, and average the slopes (Fama and MacBeth 1973):

```python
res = apt.characteristic_premia(returns, np.stack([signal, other], axis=2), lags="auto")
print(res)
```

The premium of `characteristic_1`, which predicts returns only through its correlation with the first, is near zero once both are in. The standard errors come from the variation of the slopes over time, with Newey-West `lags`. The regressions use equal weights, and extreme values can decide them: rank or winsorise the characteristics first.

If you tried many characteristics, allow for that: see [`romano_wolf`](multiple-testing.md#many-signals-against-a-benchmark-romano_wolf).

## Validation

`sort_portfolios` equals a version written stock by stock, with and without market values and separate breakpoints. `characteristic_premia` equals linearmodels' `FamaMacBeth` to 1e-9, with lags and missing values. `monotonicity_test` equals a version written from the papers, and its size and power are simulated (validation page, `monotonicity_rates`). Patton and Timmermann use the stationary bootstrap, with blocks of random length; aptests uses blocks of fixed length, as Romano and Wolf do.
