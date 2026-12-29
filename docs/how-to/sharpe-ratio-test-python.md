# Compare two Sharpe ratios in Python: is the difference significant?

One strategy has a <abbr tabindex="0" title="The average excess return divided by the standard deviation of the excess returns: return per unit of risk.">Sharpe ratio</abbr> of 0.61 a year and another 0.44. Is the first better, or was it lucky? The test of Ledoit and Wolf (2008) says how surprising the gap is, allowing for <abbr tabindex="0" title="Extreme returns that come more often than under a normal distribution.">fat tails</abbr> and for the correlation between the two:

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

**With your own data:** use two series of returns over the same periods, both minus the <abbr tabindex="0" title="What an investment without risk pays, here US Treasury bills.">risk-free rate</abbr>. `apt.read_returns("file.csv")` reads a CSV file and `apt.align` matches the dates.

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

Even with 60 years of data each ratio is uncertain by about 0.26 either way (<abbr tabindex="0" title="A range built by a method that contains the true value in about 95% of samples. If it includes zero, zero is not ruled out.">95% intervals</abbr>). The intervals overlap, but that does not settle it: the two series move together, so their difference is known better than either ratio.

## The test

```python
print(apt.sharpe_test(small_value, market))
```

```
Ledoit-Wolf Sharpe ratio test: 1.998 ~ fixed-b(1, 0.00137741), p = 0.0463 (null: SR_1 = SR_2)
```

If the true ratios were equal, a gap this large would turn up 4.6% of the time: just significant at 5%. (`fixed-b` is the distribution behind the <abbr tabindex="0" title="How often chance alone would give a result at least this extreme if the null hypothesis were true. Below 5% is usually called significant.">p-value</abbr>, a t-distribution here.) Two questions remain before believing it.

## Are the returns autocorrelated?

Returns of small, thinly traded stocks and of hedge funds often carry over from one month to the next. This <abbr tabindex="0" title="When values are related to those of earlier months. Tests that ignore it can be too sure of their result.">autocorrelation</abbr> can make the plain <abbr tabindex="0" title="How much an estimate would typically vary from one sample to another. Smaller means more precise.">standard error</abbr> too small. `lags="auto"` allows for it, and chooses 13 months here:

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

Nothing is left of the evidence.

??? note "Details: milder adjustments, and when only the number of trials is known"

    Holm's method is strict when the portfolios move together, as these do. The milder `method="bh"` gives 0.19.

    If you have the returns of the chosen strategy but know only how many others were tried, use `apt.deflated_sharpe(returns, n_trials)`. It answers a different question: is the ratio above what the best of that many would reach with no skill at all? It does not compare it with the market.

## Before you trust it

- **Not significant does not mean equal.** Sharpe ratios are hard to tell apart: here a gap of 0.16 a year needed 60 years to reach the 5% level.
- **Compare over the same periods**, before or after costs in both. `dropna=True` leaves out the months that either series lacks.
- **A lower Sharpe ratio can still be worth holding.** An asset with one can improve a portfolio that holds the benchmark: test its <abbr tabindex="0" title="The average excess return of an asset beyond what its exposure to the factors earns.">alpha</abbr> with [`alphas`](../guide/alpha-tests.md) or [`grs`](grs-test-python.md).

??? note "Details: the older test of Jobson and Korkie"

    That test, also with Memmel's correction, assumes normal returns and rejects too often when they have fat tails.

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

aptests gives the same statistic as R's PeerPerformance, up to that package's divisor of \(T - 1\): see [how it is validated](../validation.md).

Next: [all about Sharpe ratios](../guide/sharpe.md), or [testing many strategies](../guide/multiple-testing.md).
