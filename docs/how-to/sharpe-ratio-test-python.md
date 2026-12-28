# Compare two Sharpe ratios in Python: is the difference significant?

One strategy has a Sharpe ratio of 0.61 a year and another 0.44. Is the first better, or was it lucky? The test of Ledoit and Wolf (2008) says how surprising the gap is, allowing for fat tails and for the correlation between the two:

```
apt.sharpe_test(strategy_returns, benchmark_returns)
```

[Open this page as a notebook in Google Colab](https://colab.research.google.com/github/CustomBooch-oss/aptests/blob/main/notebooks/sharpe-ratio-test-python.ipynb): it runs in the browser, with nothing to install.

## The data

Small value stocks against the whole US market, monthly, from [Kenneth French's library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html):

```python
import tempfile
import urllib.request
import zipfile

import aptests as apt

LIBRARY = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"


def french(name):
    """A monthly table of Kenneth French's data library, in decimals, indexed by date."""
    with tempfile.TemporaryDirectory() as folder:
        path, _ = urllib.request.urlretrieve(f"{LIBRARY}{name}_CSV.zip", f"{folder}/data.zip")
        with zipfile.ZipFile(path) as archive:
            return apt.read_returns(archive.extract(archive.namelist()[0], folder), percent=True)


factors = french("F-F_Research_Data_Factors")["1963-07":"2023-12"]
portfolios = french("25_Portfolios_5x5")["1963-07":"2023-12"]

market = factors["Mkt-RF"]
excess = portfolios.sub(factors["RF"], axis=0)  # returns minus the risk-free rate
small_value = excess.iloc[:, 4]  # the smallest stocks with the highest book-to-market
```

**With your own data**, use two series of returns over the same periods, both minus the risk-free rate. `apt.read_returns("file.csv")` reads a CSV file and `apt.align` matches the dates.

## The two ratios

```python
both = market.to_frame("market").assign(small_value=small_value)
ratios = apt.sharpe_ratio(both)
print(12**0.5 * ratios.sharpe_ratios)  # a year
print(12**0.5 * ratios.conf_int())  # 95% confidence intervals
```

```
[0.44105    0.60596283]
[[0.17946326 0.70263675]
 [0.34997677 0.86194888]]
```

Even with 60 years of data each ratio is uncertain by about 0.26 either way. The intervals overlap, but that does not settle it: the two series move together, so their difference is known better than either ratio.

## The test

```python
print(apt.sharpe_test(small_value, market))
```

```
Ledoit-Wolf Sharpe ratio test: 1.998 ~ fixed-b(1, 0.00137741), p = 0.0463 (null: SR_1 = SR_2)
```

`fixed-b` is the distribution behind the p-value, a t-distribution here. If the true ratios were equal, a gap this large would turn up 4.6% of the time: just significant at 5%. Two questions remain before believing it.

## Are the returns autocorrelated?

Returns of small, thinly traded stocks and of hedge funds often carry over from one month to the next, which can make the plain standard error too small. `lags="auto"` allows for that, and chooses 13 months here:

```python
print(apt.sharpe_test(small_value, market, lags="auto"))
```

```
Ledoit-Wolf Sharpe ratio test: 1.562 ~ fixed-b(1, 0.0192837), p = 0.126 (null: SR_1 = SR_2)
```

The difference is no longer significant at 5%. The answer depends on the lags: p is 0.045 with one and 0.079 with six. Evidence that comes and goes with such a choice is weak.

## Was it picked because it looks good?

It was: of the 25 portfolios in the file, this one has the highest Sharpe ratio. The best of 25 looks good by luck alone, so the p-value must allow for all 25 comparisons:

```python
pvalues = [apt.sharpe_test(excess[name], market).pvalue for name in excess]
print(apt.adjust_pvalues(pvalues)[4])  # Holm's method
```

```
0.9464165342728086
```

Nothing is left of the evidence. Holm's method is strict when the portfolios move together, as these do, but the milder `method="bh"` gives 0.19. If you know only how many strategies were tried, not their returns, `apt.deflated_sharpe(returns, n_trials)` answers a different question: is the ratio above what the best of that many would reach with no skill at all? It does not compare it with the market.

## The same number by hand

```python
import numpy as np

x = both[["small_value", "market"]].to_numpy()
z = (x - x.mean(axis=0)) / x.std(axis=0)
ratio = x.mean(axis=0) / x.std(axis=0)
influence = z - ratio * (z**2 - 1) / 2  # each month's effect on the two ratios
error = (influence[:, 0] - influence[:, 1]).std() / np.sqrt(len(x))
statistic = (ratio[0] - ratio[1]) / error
assert np.isclose(statistic, apt.sharpe_test(small_value, market).statistic)
```

## Before you trust it

- **Not significant does not mean equal.** Sharpe ratios are hard to tell apart: here a gap of 0.16 a year needed 60 years to reach the 5% level.
- **Compare over the same periods**, before or after costs in both. `dropna=True` leaves out the months that either series lacks.
- **A higher Sharpe ratio is not the only reason to hold something.** An asset with a lower one can still improve a portfolio that holds the benchmark: test its alpha with [`alphas`](../guide/alpha-tests.md) or [`grs`](grs-test-python.md).
- **The older test of Jobson and Korkie**, also with Memmel's correction, assumes normal returns and rejects too often when they have fat tails.

aptests gives the same statistic as R's PeerPerformance, up to that package's divisor of \(T - 1\): see [how it is validated](../validation.md).

Next: [all about Sharpe ratios](../guide/sharpe.md), or [testing many strategies](../guide/multiple-testing.md).
