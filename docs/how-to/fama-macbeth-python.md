# Fama-MacBeth regression in Python, with Shanken standard errors

How much return do investors get for each unit of <abbr tabindex="0" title="How strongly an asset moves with a factor, also called its beta. With a beta of 1.2, a rise of 1% in the factor goes with a rise of 1.2% in the asset, if the other factors stay the same.">exposure</abbr> to a factor? A Fama-MacBeth regression estimates it. aptests reports four kinds of <abbr tabindex="0" title="How much an estimate would typically vary from one sample to another. Smaller means more precise.">standard errors</abbr> side by side, the Shanken (1992) correction among them:

```
apt.fama_macbeth(excess_returns, factors)
```

[Open this page as a notebook in Google Colab](https://colab.research.google.com/github/CustomBooch-oss/aptests/blob/main/notebooks/fama-macbeth-python.ipynb): it runs in the browser, with nothing to install.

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

The regression has two steps:

1. Regress each portfolio on the factors to get its betas.
2. In every month, regress the 25 returns on the betas. The estimates are the averages of the monthly slopes.

HML earns 0.33% a month per unit of beta. The market premium comes out negative, a well-known result on these portfolios and a sign that the model is wrong. The market is itself a portfolio, so its premium should be its own mean <abbr tabindex="0" title="A return minus the risk-free rate.">excess return</abbr>, which is positive.

## Which standard errors?

| Column | What it allows for |
|---|---|
| `fama_macbeth` | Only the variation of the monthly slopes. It treats the betas as known |
| `shanken` | Also that the betas are estimated |
| `robust` | Also that the betas are estimated, without Shanken's assumption that the variance of returns is constant, and <abbr tabindex="0" title="When values are related to those of earlier months. Tests that ignore it can be too sure of their result.">autocorrelation</abbr> with `lags` |
| `misspecification_robust` | Also that the model is wrong, as factor models usually are (Kan, Robotti and Shanken 2013) |

Report the last one unless you have a reason not to. It matters here: the market premium is significant at 5% with the first three and not with the fourth.

```python
print(result.risk_premia)
print(result.std_errors("shanken"))
print(result.tstats("misspecification_robust"))
```

**Newey-West.** `apt.fama_macbeth(excess, ff3, lags=6)` allows for autocorrelation over six months in the last two columns, and `lags="auto"` chooses the number. See [choosing the lags](../guide/fama-macbeth.md#choosing-the-lags).

## Before you trust it

- **Is a factor useless?** A factor that no portfolio moves with can still look significant here, and often does: [is my factor useless?](useless-factor.md)
- **Is a factor missing?** The last two lines of the output say that these <abbr tabindex="0" title="The part of the returns that the factors leave unexplained, month by month.">residuals</abbr> share one. If it is priced it biases the premia, and no standard error repairs that. Compare them with [`giglio_xiu`](../guide/fama-macbeth.md#omitted-factors-giglio_xiu), which needs many test assets.
- **Is the factor itself a portfolio?** Then it should earn its own mean return. [`traded_premia_test`](../guide/fama-macbeth.md) tests that.

??? note "Details: stock characteristics and missing returns"

    Regressions on stock characteristics such as size or book-to-market, instead of betas, need no first step: use [`characteristic_premia`](../guide/sorts.md).

    With missing returns, `unbalanced=True` lets each month use the assets it has.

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

aptests gives the same estimates and standard errors as Stata's `finregress fmb` and Python's linearmodels: see [coming from R or Stata](../coming-from-r-or-stata.md) and [how it is validated](../validation.md).

Next: [is my factor useless?](useless-factor.md), or [the full guide to `fama_macbeth`](../guide/fama-macbeth.md).
