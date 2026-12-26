# Characteristics and the shrinkage SDF

With dozens of stock characteristics, each one gives a long-short portfolio. Kozak, Nagel and Santosh (2020) estimate an SDF on all of them at once and shrink the coefficients instead of picking a few factors. aptests builds the portfolios with `characteristic_portfolios` and estimates the SDF with `kozak_nagel_santosh`.

For one or a few characteristics, start with portfolio sorts and period-by-period regressions of returns on them: [`sort_portfolios` and `characteristic_premia`](sorts.md).

## From stocks to portfolios: `characteristic_portfolios`

Each period, the stocks are ranked on each characteristic of the period before. The ranks are centred and divided by the sum of their absolute deviations. Every portfolio is then long half a unit and short half a unit, whatever the number of stocks, and outliers in a characteristic do not matter. A missing characteristic weighs zero, and a stock needs a return in the period to be held.

```python
import numpy as np
import pandas as pd
import aptests as apt

rng = np.random.default_rng(3)
T, N, L = 360, 400, 8  # months, stocks, characteristics
chars = rng.standard_normal((T, N, L))
premia = np.array([0.004, 0.003, 0.002, 0, 0, 0, 0, 0])  # three characteristics are priced
returns = 0.01 + 0.08 * rng.standard_normal((T, N))
returns[1:] += chars[:-1] @ premia / 3  # last month's characteristics predict this month's returns

portfolios = apt.characteristic_portfolios(returns, chars)  # (T - 1) x L
```

Row t of the characteristics must be known at the end of period t; it weights the returns of period t + 1. With long data, such as a returns file and a characteristics file with one row per stock and month, pass two frames that have a date column and a stock column, and the rows are matched on both. Every stock of a period needs the same date: a delisting return goes on the date of its month, not on the day of the delisting. A stock without a return in the next period is left out, so include delisting returns. Characteristics that come out less often than the returns, such as quarterly accounting data beside monthly returns, must be carried forward to every date first; a period in which nobody has a characteristic is refused:

```python
dates = pd.date_range("1990-01-31", periods=T, freq=pd.offsets.MonthEnd())
keys = {"date": np.repeat(dates, N), "permno": np.tile(np.arange(N), T)}
stock_returns = pd.DataFrame({**keys, "ret": returns.ravel()})
stock_chars = pd.DataFrame({**keys, **{f"c{k}": chars[..., k].ravel() for k in range(L)}})
portfolios = apt.characteristic_portfolios(stock_returns, stock_chars, asset="permno")
portfolios.head()  # one column per characteristic, from the second date
```

## The shrinkage SDF: `kozak_nagel_santosh`

The SDF is \(M_t = 1 - b'(F_t - \bar F)\) on the portfolio returns \(F_t\), with

\[ \hat b = (\Sigma + \gamma I)^{-1} \bar\mu, \qquad \gamma = \frac{\operatorname{tr}\Sigma}{\kappa^2 T}. \]

\(\kappa\) is the root expected maximum squared Sharpe ratio per period of the prior. A small \(\kappa\) shrinks hard, and most of all the coefficients of the principal components of small variance, which the data cannot price reliably.

```python
res = apt.kozak_nagel_santosh(portfolios)
print(res.summary())
res.kappa  # chosen by 3-fold cross-validation
res.params  # SDF coefficients, with res.std_errors() from the posterior
res.sdf  # the SDF, one value per period
```

- **`kappa=None`** chooses \(\kappa\) among 100 values from 0.001 to 10 by cross-validation. The periods are cut into `folds` consecutive blocks (3, as in the paper), and each value is scored by how well \(\hat b\) estimated without a block prices that block's mean returns (`res.cross_validated_rsquared`, against `res.kappa_grid`). Pass an array to choose from other values, or one number to use it as given.
- **`n_factors`** adds an L1 penalty, at the strength that leaves that many coefficients nonzero (the elastic net of their eq. 28). With **`pcs=True`** the portfolios are first rotated into their principal components. The paper finds that a few principal components price the anomalies, but a few characteristics do not. The sparse estimator has no standard errors.
- **The market**: the paper removes each portfolio's market exposure first. Before the call, regress each portfolio on the market return and subtract its beta times that return.
- **The cross-validated R-squared of the chosen \(\kappa\) is biased upwards**, because the same data chose it. Judge the SDF on later data.

## Validation

`characteristic_portfolios` equals the weights of the paper's eqs. 31 and 32 computed stock by stock, and its long frames give the same portfolios as the arrays. The L2 coefficients zero the gradients of both of the paper's penalised objectives (eqs. 26 and 27). The sparse coefficients equal scikit-learn's elastic net at the same penalties, to \(10^{-8}\). The cross-validation equals a by-hand loop over the blocks. Simulations of the paper's prior are on the [validation page](../validation.md).
