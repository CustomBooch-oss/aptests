# From raw files to a checked result

![A table of data with one bad cell marked](images/ideas/data-check.svg){ .idea }

This page goes from two CSV files to a table of results, with a check after each step. The first block makes up the files, so that the code runs as it stands. With your own files, start at step 1.

```python
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import aptests as apt

folder = Path(tempfile.mkdtemp())
rng = np.random.default_rng(3)
months = pd.period_range("2000-01", periods=240, freq="M")
f = 0.005 + 0.04 * rng.standard_normal((240, 3))
betas = rng.uniform([[0.8], [-0.4], [-0.4]], [[1.2], [1.0], [0.8]], (3, 12))
r = 0.002 + f @ betas + 0.02 * rng.standard_normal((240, 12))
r[:90, 4] = np.nan  # one portfolio starts in mid-2007
factors = pd.DataFrame(f, months.strftime("%Y%m"), ["Mkt-RF", "SMB", "HML"]).assign(RF=0.002)
portfolios = pd.DataFrame(r, months.to_timestamp("M"), [f"P{j}" for j in range(1, 13)])
(100 * factors).round(4).to_csv(folder / "factors.csv")  # in percent, dates such as 200001
(100 * portfolios).round(4).iloc[6:].to_csv(folder / "portfolios.csv")  # month-end dates, six months shorter
```

## 1. Read the files

```python
factors = apt.read_returns(folder / "factors.csv", percent=True)
portfolios = apt.read_returns(folder / "portfolios.csv", percent=True)
```

`percent=True` divides by 100. Kenneth French's files are read as downloaded: the notes above the table and the further tables below it are left out.

## 2. Make excess returns and match the dates

```python
portfolios, factors = apt.align(portfolios, factors)
excess = portfolios.sub(factors["RF"], axis=0)
factors = factors[["Mkt-RF", "SMB", "HML"]]
print(len(excess), "months")
```

`align` keeps the months that both files have, here 234. It matches monthly data by month, so `200007` and `2000-07-31` are the same period.

!!! warning "Match the dates before subtracting"

    If one table has month-end dates and the other month starts, pandas finds no date in common, and `assets.sub(...)` gives nothing but missing values.

## 3. Check the data

```python
check = apt.check_data(excess, factors)
print(check)
```

The check reports that `P5` has missing values and what they cost: `dropna=True` would keep 150 of the 234 months. It also looks for gaps in the dates, returns in percent, <abbr tabindex="0" title="One plus the return: what one unit of money grows to.">gross returns</abbr>, constant columns and <abbr tabindex="0" title="Columns that can be computed from each other, so a regression cannot tell them apart.">collinear columns</abbr>, and says which functions cannot run.

An empty `check.issues` means that nothing was found, not that the data are right.

There are three ways to go on with a portfolio that starts late:

| Choice | Keeps | Use it when |
|---|---|---|
| leave the portfolio out: `excess.drop(columns="P5")` | all months, fewer assets | the portfolio is not essential |
| `dropna=True` | all assets, fewer months | the gaps are short; every function takes it |
| `fama_macbeth(..., unbalanced=True)` | everything | many assets come and go, as stocks do; [only the Fama-MacBeth standard error](guide/fama-macbeth.md#assets-with-missing-returns-unbalancedtrue) |

```python
assets = excess.drop(columns="P5")
```

??? note "Details: gaps inside the sample, and column names"

    **Gaps.** After `dropna=True` the periods on either side of a gap count as neighbours: Newey-West lags, blocks of a bootstrap and estimation windows run across it. With many gaps inside the sample and autocorrelated returns the standard errors change, by 7% in an example with every third month missing. Missing months at the start or the end do no harm.

    **Column names.** Results carry the names of the columns as text. To join them to a frame with numbers as column names, use `frame.columns.astype(str)`. Give every column its own name: several tables of results refuse two assets with the same name, and the others show the name twice.

## 4. Test

Choose the <abbr tabindex="0" title="How many earlier months the standard errors take into account when returns are related over time.">lags</abbr> first. Monthly returns have little <abbr tabindex="0" title="When values are related to those of earlier months. Tests that ignore it can be too sure of their result.">autocorrelation</abbr>, but <abbr tabindex="0" title="The part of the returns that the factors leave unexplained, month by month.">residuals</abbr> of portfolios can have some, and `lags="andrews"` [measures it](guide/fama-macbeth.md#choosing-the-lags).

```python
grs = apt.grs(assets, factors)
dependence = apt.pesaran_cd(assets, factors)
identified = apt.rank_test(assets, factors, rng=0)
fm = apt.fama_macbeth(assets, factors, lags="andrews")
print(fm)
```

Read them in this order:

1. `identified`: if it does not reject, the <abbr tabindex="0" title="The extra average return for one unit of exposure to a factor.">premia</abbr> may mean nothing. Go to [`premia_test`](guide/identification.md#testing-premia-when-identification-is-weak-premia_test).
2. `grs`: are the <abbr tabindex="0" title="The average excess return of an asset beyond what its exposure to the factors earns.">alphas</abbr> zero?
3. `dependence`: do the residuals move together? If so, a factor may be missing.
4. `fm`: the premia, with the <abbr tabindex="0" title="Standard errors that allow for a model that does not price the assets exactly.">misspecification-robust standard errors</abbr> unless you believe that the model is exactly right.

## 5. Check the result, then make the tables

```python
everything = apt.fama_macbeth(excess, factors, unbalanced=True)
print(apt.leave_out(assets, factors).to_frame()[["Mkt-RF", "SMB", "HML", "rsquared"]])

tests = apt.tests_frame(grs, dependence, identified, method="holm")
premia = fm.to_frame("misspecification_robust", confidence_level=0.95)
print(tests)
print(premia)
```

- `everything` uses `P5` as well: do the premia move?
- `leave_out` repeats the regression without each portfolio in turn. A premium or an \(R^2\) that changes a lot rests on that portfolio.
- `tests_frame` puts several tests in one table, here with Holm's adjustment for looking at three of them.

Each result records what it was computed from (`fm.nobs`, `fm.n_dropped`, `fm.lags`). Two results are equal (`==`) when every number in them is, so you can see whether a change to the data changed the result.

To run the alpha, identification and premia tests at once, use [`evaluate`](getting-started.md#every-check-at-once), or [`aptests report`](command-line.md) from the command line. [Which test do I need?](choosing-a-test.md) lists the tests by question.
