# From returns to an answer, start to finish

**Do these factors explain these returns?** This page answers that question in six steps, from two tables of returns to a finished table of results. It uses 60 years of real data, and you can put in your own files.

[Open this page as a notebook in Google Colab](https://colab.research.google.com/github/CustomBooch-oss/aptests/blob/main/notebooks/start-to-finish.ipynb): it runs in the browser, with nothing to install. Run the cells from top to bottom.

| Step | What happens |
|---|---|
| 1. Input | two tables of returns: test assets and factors |
| 2. Check | match the dates, look for problems, see which tests suit the data |
| 3. Alphas | is there a return that the factors do not explain? |
| 4. Premia | what does each factor earn, and can the data tell? |
| 5. Compare | is the larger model better than the smaller one? |
| 6. Output | one table with every answer, saved as a file |

On this website, point at or tap a word with a dotted line under it to see what it means.

## 1. Input: two tables of returns

Both tables have one row per month:

- **Test assets** are what you want to explain. Here they are 25 portfolios of US stocks sorted by size and <abbr tabindex="0" title="The value of a company in its accounts divided by its value on the stock market. High means a value stock, low a growth stock.">book-to-market</abbr>.
- **Factors** are what you explain them with. Here they are the market, size (SMB) and value (HML).

**You do not need to download anything.** The code fetches both tables from [Kenneth French's library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html).

??? note "To use your own data instead"

    1. Save two CSV files, one with the assets and one with the factors: dates in the first column, then one column for each asset or factor, and one row per month.
    2. In Colab, click the folder icon on the left, then the upload icon, and choose both files. On your own computer, put them in the folder where you run the code.
    3. In the code below, change `MY_FILES = None` to `MY_FILES = ("assets.csv", "factors.csv")`, with the names of your files. If 1.5 in them means 1.5%, also set `PERCENT = True`.

    A factor column named `RF` is taken as the risk-free rate and subtracted from the assets, not from the factors: give the market factor in excess of it. Leave `RF` out if the assets' returns are already in excess of it.

    The comments after each result are about the 25 portfolios. Read your own numbers the same way.

```python
import tempfile
import urllib.request
import zipfile

import aptests as apt

MY_FILES = None  # or ("assets.csv", "factors.csv")
PERCENT = False  # True if 1.5 in your files means 1.5%

LIBRARY = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"


def french(name):
    """A monthly table of Kenneth French's data library, in decimals, indexed by date."""
    with tempfile.TemporaryDirectory() as folder:
        path, _ = urllib.request.urlretrieve(f"{LIBRARY}{name}_CSV.zip", f"{folder}/data.zip")
        with zipfile.ZipFile(path) as archive:
            return apt.read_returns(archive.extract(archive.namelist()[0], folder), percent=True)


if MY_FILES:
    assets, factors = (apt.read_returns(name, percent=PERCENT) for name in MY_FILES)
else:
    assets = french("25_Portfolios_5x5")["1963-07":"2023-12"]
    factors = french("F-F_Research_Data_Factors")["1963-07":"2023-12"]
print(assets.iloc[:3, :4].round(4))
print(factors.head(3))
```

```
            SMALL LoBM  ME1 BM2  ME1 BM3  ME1 BM4
date
1963-07-01      0.0113  -0.0036   0.0072  -0.0004
1963-08-01      0.0424   0.0137   0.0149   0.0251
1963-09-01     -0.0173   0.0062  -0.0100  -0.0152
            Mkt-RF     SMB     HML      RF
date
1963-07-01 -0.0039 -0.0057 -0.0084  0.0027
1963-08-01  0.0508 -0.0095  0.0172  0.0025
1963-09-01 -0.0157 -0.0025 -0.0002  0.0027
```

These are the first three months of the data, not a result yet. The upper table has the first four portfolios and the lower one the factors, where 0.01 means 1%. In July 1963 the first portfolio returned 1.13%.

??? note "What the column names mean"

    The portfolios:

    - **ME** (market equity) is the size of a company, the value of all its shares. `ME1` is the smallest of five size groups and `ME5` the largest.
    - **BM** (book-to-market) is the value of a company in its accounts divided by its value on the stock market. `BM1` is the lowest of five groups, called growth stocks, and `BM5` the highest, called value stocks.
    - The corners have names of their own: `SMALL LoBM` is the smallest companies with the lowest book-to-market, and `SMALL HiBM`, `BIG LoBM` and `BIG HiBM` are the other three.

    The factors, with their values for July 1963:

    - `Mkt-RF` is -0.0039: the whole market returned 0.39 percentage points less than `RF`, the risk-free rate (Treasury bills), which was 0.27%.
    - `SMB` (small minus big) is -0.0057: small companies returned 0.57 points less than large ones.
    - `HML` (high minus low book-to-market) is -0.0084: value stocks returned 0.84 points less than growth stocks.

    In Kenneth French's library the tables are called "25 Portfolios Formed on Size and Book-to-Market (5 x 5)" and "Fama/French 3 Factors".

One month says little. The next steps use all 726 to ask how closely each portfolio moves with the factors, and whether that explains what it earned on average.

Deeper: [from raw files to a checked result](../from-raw-files.md).

## 2. Check the data

`align` keeps the months that both tables have. If the factors have an `RF` column, the code subtracts this <abbr tabindex="0" title="What an investment without risk pays, here US Treasury bills.">risk-free rate</abbr> from the assets, which gives <abbr tabindex="0" title="A return minus the risk-free rate.">excess returns</abbr>. Then `check_data` looks for gaps, wrong units and columns that repeat each other.

```python
assets, factors = apt.align(assets, factors)
if "RF" in factors:
    assets, factors = assets.sub(factors["RF"], axis=0), factors.drop(columns="RF")
print(apt.check_data(assets, factors))

complete = assets.notna().all(axis=1) & factors.notna().all(axis=1)
assets, factors = assets[complete], factors[complete]  # the months without missing returns
```

```
25 test assets, 3 factors, 726 periods, 1963-07-31 to 2023-12-31; 726 without missing values
No issues found.
Check yourself that the test assets are excess returns, which the numbers do not show.
```

If it lists issues, read them before going on: a test on wrong data gives a confident wrong answer. If it says that one asset costs you many months, drop that column instead.

`advise` looks at the data and names the tests that suit it:

```python
advice = apt.advise(assets, factors, traded=True)
for finding in advice.findings:
    print("-", finding)
print("Suggested:", ", ".join(r.function for r in advice.recommendations))
```

```
- T = 726 periods, N = 25 test assets, K = 3 factors
- residual autocorrelation: significant (largest -0.24); factor autocorrelation: significant (largest 0.16)
- cross-sectional dependence of the residuals: Pesaran CD p = 0.001 (too small, as the residuals are autocorrelated); one component stands out, 16% of their variation
- if that factor is priced, an asset's alpha may be its premium, not mispricing
- factors without significant betas (beta_test p > 0.05): none
Suggested: alphas, grs, giglio_liao_xiu, omitted_factor_check, giglio_xiu, beta_test, fama_macbeth, traded_premia_test
```

One finding matters later: the <abbr tabindex="0" title="The part of the returns that the factors leave unexplained, month by month.">residuals</abbr> move together, so a factor may be missing from the model. `print(advice)` also gives the options to use and the reasons.

Deeper: [which test do I need?](../choosing-a-test.md)

## 3. Alphas: what do the factors not explain?

The **alpha** of an asset is its average return beyond what its <abbr tabindex="0" title="How strongly an asset moves with a factor, also called its beta. With a beta of 1.2, a rise of 1% in the factor goes with a rise of 1.2% in the asset, if the other factors stay the same.">exposure</abbr> to the factors earns. If the model is right, every alpha is zero. The test of Gibbons, Ross and Shanken (1989) asks this of all the assets together:

```python
grs = apt.grs(assets, factors)
print(grs)
print("The model is rejected" if grs.pvalue < 0.05 else "The model is not rejected")
```

```
GRS: 3.79 ~ F(25, 698), p = 2.57e-09 (null: alpha = 0)
The model is rejected
```

The small <abbr tabindex="0" title="How often chance alone would give a result at least this extreme if the null hypothesis were true. Below 5% is usually called significant.">p-value</abbr> says that the alphas are too large to be luck.

Which assets cause it? With 25 assets about one would have a p-value below 5% by chance, so the p-values are first adjusted for the number of assets (Benjamini and Hochberg 1995):

```python
alphas = apt.alphas(assets, factors)
table = alphas.to_frame()[["alphas"]].mul(100).round(2)  # % a month
table["t"] = alphas.tstats("robust").round(2)
table["adjusted p"] = apt.adjust_pvalues(alphas.pvalues("robust"), method="bh").round(4)
print(table[table["adjusted p"] <= 0.05].sort_values("alphas"))
```

```
            alphas     t  adjusted p
SMALL LoBM   -0.52 -5.81      0.0000
ME5 BM4      -0.22 -3.50      0.0038
ME2 BM1      -0.19 -2.89      0.0238
ME1 BM4       0.13  2.66      0.0386
SMALL HiBM    0.16  2.59      0.0398
BIG LoBM      0.17  4.10      0.0005
```

Six of the 25 alphas are still significant at the 5% level. The worst is the smallest growth stocks, which earn 0.52% a month less than the model says.

??? note "Details: autocorrelation"

    `advise` found some autocorrelation in the residuals and the factors: their values are related to those of earlier months. The tests here ignore it.

    - `apt.grs(assets, factors, robust=True, lags="auto")` allows for it, and rejects the model as well.
    - `apt.alphas(assets, factors, lags="auto")` allows for it in the p-values of the single alphas.

Deeper: [GRS test in Python](grs-test-python.md), [all the alpha tests](../guide/alpha-tests.md).

## 4. Premia: what does each factor earn?

A **risk premium** is the extra return for one unit of exposure to a factor. It can be estimated only if the assets differ in their exposures. So first test that no factor is useless, that is, unrelated to the returns:

```python
for test in apt.beta_test(assets, factors, robust=True, rng=0):
    print(test)
rank = apt.rank_test(assets, factors, rng=0)
print(rank)
```

```
Robust beta test, Mkt-RF: 6.732e+04 ~ wild bootstrap, 999 draws, p = 0.001 (null: beta = 0)
Robust beta test, SMB: 7.007e+04 ~ wild bootstrap, 999 draws, p = 0.001 (null: beta = 0)
Robust beta test, HML: 3.791e+04 ~ wild bootstrap, 999 draws, p = 0.001 (null: beta = 0)
Kleibergen-Paap rank test: 275.2 ~ wild bootstrap, 999 draws, p = 0.001 (null: rank([1, B]) = K)
```

Small p-values are good here:

- **The first three** say that each factor moves the assets.
- **The rank test** says that the exposures differ enough between assets to tell the premia apart.

If one is above 5%, do not trust the premia that follow. (0.001 is the smallest p-value that 999 <abbr tabindex="0" title="A way to find a p-value by simulation: make many artificial samples from the data and see how often they give a result as extreme as the real one.">bootstrap</abbr> draws can give.)

Then the regression of Fama and MacBeth (1973):

```python
premia = apt.fama_macbeth(assets, factors)
print(premia.to_frame("misspecification_robust", confidence_level=0.95).round(4))
print("Share of the differences in average returns explained:", round(premia.rsquared, 2))
```

```
        risk_premia  std_errors  tstats  pvalues   lower   upper
const        0.0123      0.0028  4.3767   0.0000  0.0068  0.0178
Mkt-RF      -0.0064      0.0033 -1.9241   0.0543 -0.0129  0.0001
SMB          0.0012      0.0011  1.0824   0.2791 -0.0010  0.0035
HML          0.0033      0.0011  2.9190   0.0035  0.0011  0.0055
Share of the differences in average returns explained: 0.63
```

The first column is the premium per month, and the last two are its <abbr tabindex="0" title="A range built by a method that contains the true value in about 95% of samples. If it includes zero, zero is not ruled out.">95% interval</abbr>:

- **Value (HML)** earns an estimated 0.33% a month.
- **Size and the market:** their intervals include zero.
- **`const`** is what an asset without any exposure would earn. For excess returns it should be near zero. Here it is 1.2% a month, a second sign that something is missing.

!!! warning "A missing factor can bias the premia"

    The residuals suggest that a factor is missing. If so, the premium of value can be biased, and these standard errors do not repair that.

??? note "Details: which standard errors"

    Step 3 rejected the model, so these are the standard errors that allow for a wrong model (Kan, Robotti and Shanken 2013). The usual ones are often too small.

Deeper: [Fama-MacBeth regression in Python](fama-macbeth-python.md), [is my factor useless?](useless-factor.md), [when a factor is missing](../guide/fama-macbeth.md#omitted-factors-giglio_xiu).

## 5. Compare: do you need all the factors?

Here the smaller model has the first factor only, the market. The test asks whether adding the others raises the best <abbr tabindex="0" title="The average excess return divided by the standard deviation of the excess returns: return per unit of risk.">Sharpe ratio</abbr> that the factors can reach:

```python
small = factors.iloc[:, :1]
print(apt.compare_models(assets, {"first factor": small, "all factors": factors}))
better = apt.sharpe_model_test(small, factors) if factors.shape[1] > 1 else None
print(better)
```

```
Factor models on the same 25 test assets, T = 726
model           K        GRS          p       A|a|  A|a|/A|r|    unexpl.     TS R^2     Sharpe     CS R^2
first factor    1      4.343  2.315e-11   0.002013      1.338      1.898     0.7421     0.1273    0.06509
all factors     3       3.79  2.569e-09  0.0009499     0.6316     0.6486     0.9142     0.1839     0.6308
A|a|: mean absolute alpha; A|r|: that of the mean returns less their average;
unexpl.: share of their variance unexplained, less sampling error (can be outside 0 to 1);
Sharpe: the highest any mix of the factors attains, per period
Nested Sharpe ratio test: 11.88 ~ fixed-b(2, 0.00137741), p = 0.0028 (null: the extra factors have zero alpha: the models have the same maximum squared Sharpe ratio)
```

The larger model wins:

- Its average alpha, ignoring the signs (`A|a|`), is less than half as large.
- It explains 63% of the differences in average returns (`CS R^2`) instead of 7%.
- The gain in the Sharpe ratio is too large to be luck (p = 0.0028).

It is better, though still not right, as step 3 showed.

Deeper: [comparing models](../guide/model-comparison.md), [compare two Sharpe ratios](sharpe-ratio-test-python.md).

## 6. Output: one table of answers

Several tests on the same data give several chances of a false alarm, so the last table also has p-values adjusted for that (Holm 1979).

```python
tests = [grs] + ([better] if better else [])
results = apt.tests_frame(*tests, method="holm")
print(results[["name", "pvalue", "adjusted_pvalues"]])

results.to_csv("tests.csv")
table.to_csv("alphas.csv")
premia.to_frame("misspecification_robust", confidence_level=0.95).to_csv("premia.csv")
```

```
                       name        pvalue  adjusted_pvalues
0                       GRS  2.569207e-09      5.138415e-09
1  Nested Sharpe ratio test  2.801890e-03      2.801890e-03
```

In Colab the three files appear under the folder icon on the left, to download. The rank test is not in the table: it checks that the premia can be estimated, not whether the model is right.

**The answer for these data.** The three factors are real and explain far more than the market alone, but they do not explain everything: six portfolios keep an alpha, and the smallest growth stocks are the main failure.

`evaluate` runs the standard checks in one call and puts them in one report:

```python
print(apt.evaluate(assets, factors))
```

```
Evaluation of a linear factor model
3 factors: Mkt-RF, SMB, HML; 25 test assets; T = 726; Newey-West lags: 0; * p < 0.05, ** p < 0.01

Table 1. Time-series regression intercepts
==============================================
            Alpha (%)      OLS   Robust    R^2
----------------------------------------------
SMALL LoBM     -0.518  (-5.65)  (-5.81)  0.908
...
```

??? note "Details: options of `evaluate`"

    Its last table also needs the risk-free rate, `risk_free=...`. As written it ignores autocorrelation; `lags="auto"` allows for it in the tests that can.

## Where to go next

- One test in depth: [GRS](grs-test-python.md), [Fama-MacBeth](fama-macbeth-python.md), [useless factors](useless-factor.md), [Sharpe ratios](sharpe-ratio-test-python.md). Each is also a notebook.
- [Which test do I need?](../choosing-a-test.md) lists every test by question, including many strategies, many candidate factors and stock characteristics.
- [How the results are validated](../validation.md), function by function.
