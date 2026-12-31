# Portfolio sorts and stock characteristics

![Portfolios sorted on a characteristic, with rising mean returns](../images/ideas/portfolio-sorts.svg){ .idea }

Does a characteristic, such as size, predict stock returns? `sort_portfolios` groups stocks by the characteristic, and `characteristic_premia` regresses returns on it. `monotonicity_test` checks whether mean returns rise from one sorted portfolio to the next.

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

Row t of the characteristic must be known at the end of period t. The characteristic in row t sorts the stocks, and the portfolios earn their returns in period t + 1, so the result has one period fewer.

- With arrays, the first row of the result is the second period: pair it with `factors[1:]`.
- Accounting data are known months after the period they describe: shift them before the call.
- Check that no month is missing. A month missing from both frames is skipped, so the next sort uses a two-month-old characteristic.

??? note "Details: frames"
    Frames give a result with dates, for `align`. Long pandas or Polars frames with one row per stock and date work as in [`characteristic_portfolios`](characteristics.md#from-stocks-to-portfolios-characteristic_portfolios).

!!! warning "Data in which each return already stands beside the characteristic known before it"
    Many files hold, in a month's row, that month's return and characteristics known before the month began. Passed as they are, these are matched one month too late, and a fast-changing signal seems to predict little. Move the characteristics back one month first, as below.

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

- **Weights.** Equal by default, or `market_values`. Equal weights give most say to the many tiny, costly-to-trade stocks.
- **Breakpoints.** By default, breakpoints split all stocks into groups with equal numbers of stocks. For NYSE breakpoints (Fama and French), pass `breakpoint_stocks`, true for NYSE stocks.
- **Delisting.** Include delisting returns, or failures will be missing from the portfolio that held them.

??? note "Details: ties and missing returns"
    A stock without a return in the next period is left out.

    A stock exactly at a breakpoint goes to the lower group. A characteristic with many equal values (zero dividends) can leave a group empty, which is an error, not a missing return.

The portfolios serve as test assets or factors for the other functions. The long-short return is the last column minus the first:

```python
long_short = portfolios[:, -1] - portfolios[:, 0]
print(apt.sharpe_ratio(long_short))
```

## Do mean returns rise at every step? `monotonicity_test`

The long-short test sees only the extreme portfolios; `monotonicity_test` looks at the whole pattern.

```python
print(apt.monotonicity_test(portfolios, rng=0))
```

A small p-value is evidence *for* a rise at every step. The default is the conservative test of Romano and Wolf (2013), whose null is that at least one step is flat or falls.

- The default rejects only when every step is clear on its own, so it needs long samples and few portfolios.
- Use `lags` when returns are autocorrelated.

!!! warning "The Patton and Timmermann test"
    With `method="patton_timmermann"`, when most steps are steep and one is flat, this original test (Patton and Timmermann 2010) finds a "monotonic" relation far too often. Romano and Wolf advise against it unless the relation is known to rise everywhere or nowhere.

??? note "Details: the statistic and rejection rates"
    One unusual portfolio can decide the long-short test.

    With \(\Delta_i\) the mean return of portfolio \(i + 1\) less that of portfolio \(i\), the statistic is the smallest t-statistic of the steps, \(J = \min_i \hat\Delta_i / s_i\).

    The Patton and Timmermann test takes its p-value from portfolios whose means are all equal, which is not the hardest case.

    The first two rows of each block are true nulls. Rejection rates at 5%, with 480 months:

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

## Regressions on characteristics: `characteristic_premia`

Sorts handle one or two characteristics. To hold several fixed, `characteristic_premia` regresses each period's returns on the previous period's characteristics and averages the slopes (Fama and MacBeth 1973).

```python
res = apt.characteristic_premia(returns, np.stack([signal, other], axis=2), lags="auto")
print(res)
```

In this example, `characteristic_1` is `other`. It predicts returns only through its correlation with `signal`, so its premium is near zero when both are in the regression.

- The regressions use equal weights, and extreme values can decide them: rank or winsorise the characteristics first.
- If you tried many characteristics, allow for that: see [`romano_wolf`](multiple-testing.md#many-signals-against-a-benchmark-romano_wolf).

??? note "Details: standard errors"
    The standard errors come from the variation of the slopes over time, with Newey-West `lags`.

## Validation

The three functions agree with independent versions.

??? note "Details: checks"
    - `sort_portfolios` equals a version written stock by stock, with breakpoints in exact fractions, with and without market values and separate breakpoints.
    - `characteristic_premia` equals linearmodels' `FamaMacBeth` to 1e-9, with lags and missing values.
    - `monotonicity_test` equals a version written from the papers, and its size and power are simulated (validation page, `monotonicity_rates`).

    Patton and Timmermann use the stationary bootstrap, with blocks of random length. aptests uses blocks of fixed length, as Romano and Wolf do.
