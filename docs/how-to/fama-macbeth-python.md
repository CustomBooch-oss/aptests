# Fama-MacBeth regression in Python, with Shanken standard errors

A Fama-MacBeth regression estimates how much return investors get for each unit of exposure to a factor. aptests runs both steps and reports four kinds of standard errors side by side, the Shanken (1992) correction among them:

```
apt.fama_macbeth(excess_returns, factors)
```

[Open this page as a notebook in Google Colab](https://colab.research.google.com/github/CustomBooch-oss/aptests/blob/main/notebooks/fama-macbeth-python.ipynb): it runs in the browser, with nothing to install.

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

## The regression

```python
result = apt.fama_macbeth(excess, ff3)
print(result)
```

```
Two-pass cross-sectional regression (OLS weights), T = 726, N = 25, cross-sectional R^2 = 0.631 (se 0.149)
t-statistics by standard-error type:
            estimate  fama_macbeth  shanken  robust  misspecification_robust
const        0.01231          4.73     4.64    4.70                     4.38
Mkt-RF     -0.006412         -2.07    -2.05   -2.04                    -1.92
SMB         0.001241          1.08     1.07    1.08                     1.08
HML         0.003286          2.91     2.91    2.92                     2.92
The residuals share a factor that the model leaves out. If it is priced, these premia are
biased, and no standard error above corrects that: compare them with giglio_xiu.
```

It first regresses each portfolio on the factors to get its betas, then, in every month, the 25 returns on the betas. The estimates are the averages of the monthly slopes: HML earns 0.33% a month per unit of beta. The market premium comes out negative here, a well-known result on these portfolios and a sign that the model is wrong: the market is itself a portfolio, so its premium should be its own mean excess return, which is positive.

## Which standard errors?

| Column | What it allows for |
|---|---|
| `fama_macbeth` | Only the variation of the monthly slopes. It treats the betas as known |
| `shanken` | Also that the betas are estimated |
| `robust` | Also that the betas are estimated, without Shanken's assumption that the variance of returns is constant, and autocorrelation with `lags` |
| `misspecification_robust` | Also that the model is wrong, as factor models usually are (Kan, Robotti and Shanken 2013) |

Report the last one unless you have a reason not to. It does not repair a premium that is biased because the model leaves out a priced factor. It matters here: the market premium is significant at 5% with the first three and not with the fourth.

```python
print(result.risk_premia)
print(result.std_errors("shanken"))
print(result.tstats("misspecification_robust"))
```

**Newey-West.** `apt.fama_macbeth(excess, ff3, lags=6)` allows for autocorrelation over six months in the last two columns, and `lags="auto"` chooses the number. [Choosing the lags](../guide/fama-macbeth.md#choosing-the-lags) says when it is needed.

## The same number by hand

```python
import numpy as np

R, F = excess.to_numpy(), ff3.to_numpy()
T, N = R.shape
betas = np.linalg.lstsq(np.column_stack([np.ones(T), F]), R, rcond=None)[0][1:].T  # step 1: time series
X = np.column_stack([np.ones(N), betas])
slopes = np.linalg.lstsq(X, R.T, rcond=None)[0].T  # step 2: one cross-section a month
premia, errors = slopes.mean(axis=0), slopes.std(axis=0) / np.sqrt(T)
assert np.allclose(premia, result.risk_premia)
assert np.allclose(errors, result.std_errors("fama_macbeth"))
```

## Before you trust it

- **Check that the factors are not useless.** A factor that no portfolio moves with can still look significant here, and often does: [is my factor useless?](useless-factor.md)
- **Is a factor missing?** The last two lines of the output say that these residuals share one. A missing factor that is priced biases the premia, whatever the standard errors: compare them with [`giglio_xiu`](../guide/fama-macbeth.md#omitted-factors-giglio_xiu), which needs many test assets.
- **A factor that is itself a portfolio should earn its own mean return.** [`traded_premia_test`](../guide/fama-macbeth.md) tests that.
- **Regressions on stock characteristics** such as size or book-to-market, instead of betas, need no first step: use [`characteristic_premia`](../guide/sorts.md).
- **Missing returns:** `unbalanced=True` lets each month use the assets it has.

aptests gives the same estimates and standard errors as Stata's `finregress fmb` and Python's linearmodels: see [coming from R or Stata](../coming-from-r-or-stata.md) and [how it is validated](../validation.md).

Next: [is my factor useless?](useless-factor.md), or [the full guide to `fama_macbeth`](../guide/fama-macbeth.md).
