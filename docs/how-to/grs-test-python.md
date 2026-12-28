# GRS test in Python

The Gibbons, Ross and Shanken (1989) test asks whether a factor model prices a set of portfolios: are all the alphas zero together? With aptests it is one line:

```
apt.grs(excess_returns, factors)
```

[Open this page as a notebook in Google Colab](https://colab.research.google.com/github/CustomBooch-oss/aptests/blob/main/notebooks/grs-test-python.ipynb): it runs in the browser, with nothing to install.

## The data

The 25 portfolios of Fama and French, sorted by size and book-to-market, and their three factors, downloaded from [Kenneth French's library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html):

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

ff3 = factors[["Mkt-RF", "SMB", "HML"]]
excess = portfolios.sub(factors["RF"], axis=0)  # returns minus the risk-free rate
```

**With your own data**, read a CSV file with `apt.read_returns("file.csv")`, or use any pandas, Polars or NumPy table with one row per period and one column per asset. Then match the dates of the two tables with `apt.align` and look for problems with `apt.check_data`. [Getting started](../getting-started.md) says what the tests expect.

## The test

```python
print(apt.grs(excess, ff3[["Mkt-RF"]]))  # the CAPM
print(apt.grs(excess, ff3))  # the three-factor model
```

```
GRS: 4.343 ~ F(25, 700), p = 2.31e-11 (null: alpha = 0)
GRS: 3.79 ~ F(25, 698), p = 2.57e-09 (null: alpha = 0)
```

The p-values are far below 5%, so both models are rejected: some of the 25 portfolios earn more or less than their factor exposures explain. The test returns an object: `result = apt.grs(excess, ff3)` has `result.statistic`, `result.pvalue` and `result.df`. With 726 months even small alphas are found, so look at their size as well.

## Which portfolios cause it?

```python
alphas = apt.alphas(excess, ff3)
table = alphas.to_frame()
print((100 * table["alphas"]).sort_values().round(2).iloc[[0, 1, 2, -3, -2, -1]])  # % a month
```

```
SMALL LoBM   -0.52
ME5 BM4      -0.22
ME2 BM1      -0.19
ME1 BM4       0.13
SMALL HiBM    0.16
BIG LoBM      0.17
```

The smallest growth stocks lose 0.52% a month against the model, the well-known small-growth puzzle. `print(alphas)` shows every alpha with its t-statistics.

## The same number by hand

The test compares the alphas with their sampling error, \(F = \frac{T-N-K}{N}\,\frac{\hat\alpha'\hat\Sigma^{-1}\hat\alpha}{1+\bar f'\hat\Omega^{-1}\bar f}\), where both covariances divide by \(T\):

```python
import numpy as np
from scipy import stats

R, F = excess.to_numpy(), ff3.to_numpy()
T, N, K = *R.shape, F.shape[1]
X = np.column_stack([np.ones(T), F])
coefs = np.linalg.lstsq(X, R, rcond=None)[0]
residuals = R - X @ coefs
alpha, mean = coefs[0], F.mean(axis=0)
sigma = residuals.T @ residuals / T
omega = np.cov(F.T, ddof=0)
quadratic = alpha @ np.linalg.solve(sigma, alpha)
statistic = (T - N - K) / N * quadratic / (1 + mean @ np.linalg.solve(omega, mean))
print(statistic, stats.f.sf(statistic, N, T - N - K))
assert np.isclose(statistic, apt.grs(excess, ff3).statistic)
```

Dividing the factors' covariance by \(T - 1\) instead, as some code does, gives a slightly different number that is not exactly F-distributed.

## Before you trust it

- **Use excess returns** for the portfolios, and factors that are themselves returns, such as Mkt-RF, SMB and HML. For other factors, such as consumption growth, an alpha of zero is not what the model says: use [`csrt` or `rsquared_value_test`](../guide/fama-macbeth.md).
- **It needs more periods than portfolios and factors together.** With more assets than that, use [`pesaran_yamagata`](../guide/alpha-tests.md).
- **It assumes normal returns with constant variance.** `apt.grs(excess, ff3, robust=True)` drops both, but still needs several times as many periods as assets to be accurate.
- **A model that is not rejected is not proved right.** The sample may be too short to tell: [`grs_power`](../guide/alpha-tests.md#is-the-sample-long-enough-grs_power) gives the chance of finding a model that is wrong by a given amount.

aptests gives the same statistic as the R package spantest and as Stata's `estat grstest, finite`: see [coming from R or Stata](../coming-from-r-or-stata.md) and [how it is validated](../validation.md).

Next: [Fama-MacBeth regression in Python](fama-macbeth-python.md), or [all the alpha tests](../guide/alpha-tests.md).
