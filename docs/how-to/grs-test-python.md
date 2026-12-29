# GRS test in Python

Does a factor model price a set of portfolios? The Gibbons, Ross and Shanken (1989) test asks whether all the <abbr tabindex="0" title="The average excess return of an asset beyond what its exposure to the factors earns.">alphas</abbr> are zero together:

```
apt.grs(excess_returns, factors)
```

[Open this page as a notebook in Google Colab](https://colab.research.google.com/github/CustomBooch-oss/aptests/blob/main/notebooks/grs-test-python.ipynb): it runs in the browser, with nothing to install.

## The data

The code downloads the 25 portfolios of Fama and French, sorted by size and <abbr tabindex="0" title="The value of a company in its accounts divided by its value on the stock market. High means a value stock, low a growth stock.">book-to-market</abbr>, and their three factors from [Kenneth French's library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html):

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

**With your own data:** give any pandas, Polars or NumPy table with one row per period and one column per asset. `apt.read_returns("file.csv")` reads a CSV file. Then match the dates of the two tables with `apt.align` and look for problems with `apt.check_data`. See [Getting started](../getting-started.md).

## The test

```python
print(apt.grs(excess, ff3[["Mkt-RF"]]))  # the CAPM
print(apt.grs(excess, ff3))  # the three-factor model
```

```
GRS: 4.343 ~ F(25, 700), p = 2.31e-11 (null: alpha = 0)
GRS: 3.79 ~ F(25, 698), p = 2.57e-09 (null: alpha = 0)
```

The <abbr tabindex="0" title="How often chance alone would give a result at least this extreme if the null hypothesis were true. Below 5% is usually called significant.">p-values</abbr> are far below 5%, so both models are rejected: some of the 25 portfolios earn more or less than their <abbr tabindex="0" title="How strongly an asset moves with a factor, also called its beta. With a beta of 1.2, a rise of 1% in the factor goes with a rise of 1.2% in the asset, if the other factors stay the same.">factor exposures</abbr> explain.

With 726 months even small alphas are found, so look at their size as well. For the numbers themselves, `result = apt.grs(excess, ff3)` has `result.statistic`, `result.pvalue` and `result.df`.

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

The smallest growth stocks lose 0.52% a month against the model, the well-known small-growth puzzle. `print(alphas)` shows every alpha with its <abbr tabindex="0" title="An estimate divided by its standard error. Beyond about 2, up or down, is usually called significant.">t-statistics</abbr>.

## Before you trust it

- **Use <abbr tabindex="0" title="A return minus the risk-free rate.">excess returns</abbr>** for the portfolios, and factors that are themselves returns, such as Mkt-RF, SMB and HML.
- **It needs more periods than portfolios and factors together.** With more assets than that, use [`pesaran_yamagata`](../guide/alpha-tests.md).
- **It assumes normal returns with constant variance.** `apt.grs(excess, ff3, robust=True)` drops both, but still needs several times as many periods as assets to be accurate.
- **A model that is not rejected is not proved right.** The sample may be too short to tell.

??? note "Details: other factors, and samples that are too short"

    For factors that are not returns, such as consumption growth, an alpha of zero is not what the model says. Use [`csrt` or `rsquared_value_test`](../guide/fama-macbeth.md).

    [`grs_power`](../guide/alpha-tests.md#is-the-sample-long-enough-grs_power) gives the chance of finding a model that is wrong by a given amount.

## The same number by hand

The test compares the alphas with their sampling error. Both covariances divide by \(T\):

\[ F = \frac{T-N-K}{N}\,\frac{\hat\alpha'\hat\Sigma^{-1}\hat\alpha}{1+\bar f'\hat\Omega^{-1}\bar f} \]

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

Some code divides the factors' covariance by \(T - 1\) instead. The number is then slightly different and not exactly F-distributed.

aptests gives the same statistic as the R package spantest and as Stata's `estat grstest, finite`: see [coming from R or Stata](../coming-from-r-or-stata.md) and [how it is validated](../validation.md).

Next: [Fama-MacBeth regression in Python](fama-macbeth-python.md), or [all the alpha tests](../guide/alpha-tests.md).
