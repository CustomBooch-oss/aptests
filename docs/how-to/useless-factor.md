# Is my factor useless? Checking a significant risk premium

A factor can have a large t-statistic in a Fama-MacBeth regression and have nothing to do with returns. This page makes up such a factor from random numbers, gets a t-statistic of 4.2 for it on real data, and shows the one-line test that finds it out.

[Open this page as a notebook in Google Colab](https://colab.research.google.com/github/CustomBooch-oss/aptests/blob/main/notebooks/useless-factor.ipynb): it runs in the browser, with nothing to install.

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

## A factor of random numbers

```python
import numpy as np

noise = 0.03 * np.random.default_rng(1).standard_normal(len(ff3))
model = ff3[["Mkt-RF"]].assign(noise=noise)
print(apt.fama_macbeth(excess, ff3[["Mkt-RF"]]).rsquared)  # the market alone
result = apt.fama_macbeth(excess, model)
print(result.rsquared)
print(result.tstats("fama_macbeth"))  # constant, Mkt-RF, noise
```

```
0.06508947568140044
0.36317476892386036
[1.33161669 0.44373417 4.2346163 ]
```

Random numbers have a t-statistic of 4.2, and adding them raises the R-squared from 7% to 36%. On this evidence alone it would pass for a new risk factor.

This example was picked because it looks good, but it is not rare. Of 1,000 such factors (seeds 0 to 999) on the same portfolios, 59% were significant at the 5% level with the Fama-MacBeth errors, 27% with Shanken's and 14% with the misspecification-robust ones.

**Why it happens.** The true betas on a useless factor are all zero, so the estimated ones are pure estimation error. The second step divides by the spread of these tiny numbers, which gives large and unstable premia, and the usual standard errors do not know it (Kan and Zhang 1999). It happens when the rest of the model is wrong, as the market alone is on these portfolios: the random betas then pick up some of the returns it leaves unexplained.

## The check: does any portfolio move with it?

```python
for name, test in zip(model.columns, apt.beta_test(excess, model), strict=True):
    print(name, test.pvalue)
```

```
Mkt-RF 0.0
noise 0.3811531231442471
```

`beta_test` asks whether all 25 betas on a factor are zero. For the market that is rejected beyond doubt. For the random numbers it is not (p = 0.38): nothing shows that any portfolio moves with them, so **their premium cannot be trusted, whatever its t-statistic**. The same test did not reject for 94% of the 1,000 made-up factors.

With several factors, also check that the betas are different enough to tell the factors apart:

```python
print(apt.rank_test(excess, model, rng=0).pvalue)  # 0.321: not identified
print(apt.rank_test(excess, ff3, rng=0).pvalue)  # 0.001, the smallest possible: identified
```

The null is that the premia are not identified. A large p-value means the data do not show that they are: do not read them from the t-statistics.

## What to do

1. Run `beta_test` and `rank_test` before looking at any risk premium. `apt.evaluate(excess, ff3)` runs them with the other standard checks.
2. If a factor fails, leave it out, or use test assets that move with it.
3. If its betas are small but not zero, use a test that stays valid with weak betas: [`premia_test` and `premia_interval`](../guide/identification.md#testing-premia-when-identification-is-weak-premia_test).
4. Passing is necessary, not sufficient: a factor can have betas and still earn no premium.

Factors that are not returns, such as macroeconomic series, sentiment or news indexes, fail most often. Their p-values are safe with many assets as long as the bootstrap stays on: with `bootstrap=0` the rank test and the robust beta test reject far too often ([figures](../guide/identification.md)).

Next: [useless factors and identification](../guide/identification.md), or [testing a new factor from start to finish](../tutorial-new-factor.md).
