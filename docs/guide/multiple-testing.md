# Multiple testing and the factor zoo

Hundreds of variables have been proposed as factors that explain the cross-section of returns. If each is tested at the 5% level, about one in twenty useless candidates looks significant by chance. Harvey, Liu and Zhu (2016) argue that, given how many factors have been tried, a new factor needs a t-statistic above about 3, not 2, to be taken seriously.

`adjust_pvalues` turns a set of p-values into adjusted ones; reject the hypotheses whose adjusted p-value is below your level.

```python
import numpy as np
import aptests as apt

pvalues = np.array([0.0001, 0.004, 0.019, 0.03, 0.04, 0.2, 0.5])
for method in ["bonferroni", "holm", "bh", "by"]:
    print(method, apt.adjust_pvalues(pvalues, method=method).round(3))
```

| Method | Controls | When to use it |
| :--- | :--- | :--- |
| `"bonferroni"` | family-wise error rate: the chance of even one false rejection | rarely: Holm does the same job with more power |
| `"holm"` (default) | family-wise error rate | a few tests, where any false positive is costly |
| `"bh"` | false discovery rate: the expected share of false rejections among the rejections | many tests that are independent or positively correlated |
| `"by"` | false discovery rate under any dependence | many tests with unknown correlation, as with candidate factors |

The p-values can come from any test in the package: one per factor from `beta_test` or `fama_macbeth`, one per strategy from `sharpe_test`, or one per model from `grs`. `tests_frame` takes the test results themselves, puts them in one table and, with `method`, adds the adjusted p-values (it needs pandas):

```python
rng = np.random.default_rng(0)
factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
assets = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((240, 10))
table = apt.tests_frame(apt.grs(assets, factors), apt.beta_test(assets, factors), method="by")
print(table[["name", "statistic", "pvalue", "adjusted_pvalues"]])
```

```python
from scipy import stats

t_stats = np.array([2.1, 2.5, 3.2, 1.4, 4.0])  # say, Fama-MacBeth t-statistics of five candidate factors
p = 2 * stats.norm.sf(np.abs(t_stats))
print(apt.adjust_pvalues(p, method="by") < 0.05)
```

When you kept only the best results, say how many tests there were with `n_tests`. A signal with p = 0.0004, the best of 200 tried:

```python
print(apt.adjust_pvalues([0.0004], n_tests=200))  # 0.08: not significant at 5%
```

Two caveats:

- **Count every test you ran**, not just those you report. The adjustment only helps if the family is complete. Factors tried in earlier papers count too, which is the point of the t > 3 rule.
- **These methods take the p-values as given.** They do not fix a p-value that is wrong to begin with, such as a Fama-MacBeth t-statistic for a useless factor. Check [identification](identification.md) first.

## Many signals against a benchmark: `romano_wolf`

With the return series of every signal you tried, test their alphas on a benchmark model together. `romano_wolf` resamples the periods, so it uses the actual correlation between the signals, where Holm's adjustment must allow for the worst case. The chance of one or more false discoveries stays near the level.

```python
rng = np.random.default_rng(1)
market = 0.005 + 0.045 * rng.standard_normal((360, 1))
common = 0.02 * rng.standard_normal((360, 1))  # what the signals have in common
signals = 0.3 * market + common + 0.01 * rng.standard_normal((360, 200))
signals[:, 0] += 0.0045  # only the first has an alpha

res = apt.romano_wolf(signals, market, alternative="greater", rng=0)
print(res.rejected())
print(res)
```

`factors=None` tests the mean returns instead. `alternative="two-sided"` (the default) also finds negative alphas. The functions differ in what they ask: `romano_wolf` which of many return series have an alpha, `harvey_liu` which factors help to price a given set of test assets.

With the best strategy's returns only, and the number tried, [`deflated_sharpe`](sharpe.md#the-best-of-many-deflated_sharpe) compares its Sharpe ratio with the best that luck would give.

## Which funds have skill? `giglio_liao_xiu`

Test whether each fund's alpha is positive, and allow for the number of funds. That is not enough if the model leaves out a priced factor: every fund that loads on it then seems to have skill. `giglio_liao_xiu` (Giglio, Liao and Xiu 2021) finds such hidden factors in what the funds' returns have in common, takes out their premia and tests what is left:

```python
from scipy import stats

rng = np.random.default_rng(7)
T, N = 240, 300
factors = 0.005 + 0.03 * rng.standard_normal((T, 3))
funds = factors @ rng.normal(0.4, 0.3, (3, N)) + 0.015 * rng.standard_normal((T, N))
funds[:, :15] += 0.005  # 15 funds have skill
hidden = 0.006 + 0.03 * rng.standard_normal(T)  # a priced factor that you did not think of
exposed = funds + np.outer(hidden, rng.normal(0, 0.5, N))

res = apt.giglio_liao_xiu(exposed, factors)
print(
    res.n_components, len(res.rejected()), (np.flatnonzero(res.pvalues <= 0.05) < 15).sum()
)  # 1 15 15: all right

t = apt.alphas(exposed, factors).tstats("robust")
names = np.flatnonzero(apt.adjust_pvalues(stats.norm.sf(t), method="bh") <= 0.05)
print(len(names), (names < 15).sum())  # 70 12: 58 are wrong
```

The first list has the 15 skilled funds and no others, which is lucky: a false discovery rate of 5% allows a few wrong names. In the second, which ignores the hidden factor, most names are wrong. If the returns are in a data frame, pass the frame itself and not its `.values`: the results then carry the funds' names instead of `asset_0`, `asset_1` and so on. `res.to_frame()` has every fund with its alpha, t-statistic and p-values, and `res.components` the hidden factors: compare them with bonds, momentum or a style index to find out what they are.

In simulations with one or two hidden factors, 60 to 600 months and 50 to 1,000 funds, 3% to 5% of the names were wrong, against 13% to 76% when the hidden factors were ignored ([validation](../validation/many-assets.md)). What to look out for:

- **Autocorrelated returns.** Hedge funds with illiquid holdings often have an autocorrelation of 0.2 or more. Then 14% of the names were wrong with 0.2, and 30% with 0.4. Use `lags=4` with monthly data: 4% to 6% were wrong, from 60 months on (7% with an autocorrelation of 0.6 and 60 months), and it costs almost nothing when there is no autocorrelation. `advise` reports the autocorrelation and then recommends the test with `lags=4`.
- **Smoothed returns.** Some funds report averages of this month's and earlier returns, so last month's factors move this month's returns too. Use `lags=4`, add the factors of the last two months as further columns of `factors`, and set `n_components` one or two higher, as a hidden factor is smoothed as well. Then 5% of the names were wrong with 120 months or more, and 7% to 8% with 60 months or when funds also open and close; without the higher `n_components` 5% to 9%.
- **The number of hidden factors** is that of the components that stand out. Set `n_components` one higher and compare: one too many costs little, one too few brings the problem back.
- **Funds of very different volatility, and turbulent months** are allowed for, beyond the paper: volatile funds and turbulent months count less in the search for hidden factors.
- **The test as the paper prints it** is `small_sample=False`. It is meant for long samples: with 60 months 9% to 10% of the names were wrong in simulations ([differences](../validation.md#where-aptests-departs-from-the-published-method)).
- **A hidden factor that few funds hold**, or a weak one held by a fifth of them, may not be found. Its premium then looks like skill: in simulations of a style held by 5% to 20% of the funds, 9% to 23% of the names were wrong. If the names on the list share a style, look at the next point.
- **Skill that goes with a style.** If the skilled funds also hold more of a hidden factor than the others do, no test can tell their skill from its premium. In simulations with 10% to 30% skilled funds, 8% to 21% of the names were wrong and as few as 46% of the skilled funds were found; with the style among `factors` it was 4% to 5%, and over 95%. So put an index of every style you know of into `factors` from the start, not only after seeing the list: choosing factors by the names they remove is another look at the same data.
- **The 5% is an average over samples.** In one sample the share of wrong names can be far from it: with 200 funds its standard deviation is about 6 points, and with 50 about 12.
- **`traded=False`** if some of `factors` are not returns.

To limit the chance of even one wrong name instead of their share, use `romano_wolf(..., alternative="greater")`, with a model that leaves nothing out.

**Funds that open and close.** Mark the missing returns by NaN and use `unbalanced=True`, which tests each fund on its own months:

```python
gaps = exposed.copy()
gaps[:100, ::3] = np.nan  # every third fund opens after 100 months
gaps[180:, 1::3] = np.nan  # and another third closes after 180
res = apt.giglio_liao_xiu(gaps, factors, unbalanced=True)
print(
    res.n_components, len(res.rejected()), (np.flatnonzero(res.pvalues <= 0.05) < 15).sum()
)  # 1 13 13: two of the 15 are not found, and no name is wrong
```

- Keep the funds that closed: a list of survivors looks more skilled than it was.
- Each fund needs at least 20 months more than there are factors, and each month 20 funds. The error names the first fund or month with fewer, for you to leave out.
- With hidden factors, 20 funds must have returns before and after every date. Without them nothing links the hidden factors of the early years with those of the late ones.

`alphas` and `romano_wolf` need every fund in every month; `dropna=True` keeps only the months in which all exist.

## Choosing factors from many candidates: `harvey_liu`

Harvey and Liu (2021) select factors one at a time and adjust for the number of candidates tried. Each test asset's time-series intercept measures what the model leaves unexplained; a candidate is judged by how much adding it shrinks the intercepts, scaled by their standard errors (the statistic SI, negative when the candidate helps). To ask whether the best candidate's SI could be luck, each candidate is replaced by its part that the factors already selected explain (its regression on them minus the intercept), which by construction adds nothing in the sample, and the periods are resampled. The minimum SI over all candidates in each resample gives the distribution of the best result luck alone produces.

```python
import numpy as np
import aptests as apt

rng = np.random.default_rng(1)
mkt = 0.012 + 0.045 * rng.standard_normal(240)
noise = 0.03 * rng.standard_normal((240, 2))  # two candidates that price nothing
returns = np.outer(mkt, rng.uniform(0.5, 1.5, 20)) + 0.03 * rng.standard_normal((240, 20))
res = apt.harvey_liu(returns, np.column_stack([mkt, noise]), bootstrap=199, rng=0)
print(res)
print(res.to_frame().round(3))
```

- `baseline` keeps some factors in the model from the start: only the others are candidates.
- `method="median"` uses medians of the scaled intercepts, which the paper prefers with individual stocks; `market_values` (periods by assets) weights the assets by size.
- `unbalanced=True` takes individual stocks that enter and leave the sample. The null is then imposed asset by asset, so that the pseudo-factor leaves each asset's intercept unchanged over its own periods.
- `lags` resamples blocks of `lags + 1` periods, the paper's robustness check for autocorrelated returns.
- The test keeps its size for useless candidates with mean 0 (2.7% at 5% in the validation design) but not for useless candidates whose means are far from 0: with means of 0.5% a month one was selected 20.5% of the time. The null replaces each candidate by its demeaned part, which leaves out the spread that a candidate's mean, times the noise in each asset's loading on it, adds to the intercepts. Treat a selected factor with a large mean and little else to recommend it with that in mind.

## A new factor against the zoo: `feng_giglio_xiu`

Feng, Giglio and Xiu (2020) ask whether a new factor adds to hundreds of existing ones. Its SDF loading, not its risk premium, answers that: a factor can earn a premium only because it is correlated with factors already in the SDF. With many controls the regression of mean returns on all covariances is infeasible or noisy, and choosing the controls by LASSO alone leaves out some that matter and biases the estimate. The double selection keeps both the controls that explain mean returns and those whose exposures move with the new factor's, then estimates the loading by OLS on those, with a standard t-test.

```python
rng = np.random.default_rng(2)
zoo = 0.03 * rng.standard_normal((300, 12))  # existing factors; the first two are priced
new = 0.5 * zoo[:, :1] + 0.02 * rng.standard_normal((300, 1))  # tracks the first; not in the SDF
betas = rng.standard_normal((60, 13))
mean = 0.004 + betas[:, :3] @ np.array([0.006, 0.012, 0.009])  # the new factor's premium: half the first's
returns = mean + np.column_stack([new, zoo]) @ betas.T + 0.02 * rng.standard_normal((300, 60))
res = apt.feng_giglio_xiu(returns, new, zoo, repeats=3, rng=0)
print(res)
print(res.selection_frequency)
```

- The penalties are chosen by cross-validation over random folds of periods. Different random splits choose different penalties, so the paper averages over 200 splits; `repeats` (20 by default) does the same, and `selection_frequency` shows how often each control was selected across the splits.
- `penalty` fixes the three penalties instead, for checks of how much the conclusion depends on them.
- `params_single` is the estimate with the first selection alone, which the paper shows can be biased; compare it with `params`.
- The t-test needs many fewer controls than test assets. In the paper's simulation design it kept its size (5% to 7% at 5% with T = 480) with 50 controls and 200 assets, rejected 6% to 9% with 50 and 100 at T = 240, and up to 14% with 100 and 100, where the standard error was about a quarter too small. With a zoo as large as the cross-section of test assets, add test assets (more portfolios) before reading the t-statistic.
- With few test assets the standard error is too small even with few controls: with 25 assets and 5 controls it rejected a true loading of zero 7% of the time when the betas differed a lot across assets (standard deviation 0.3) and 20% when they differed little (0.1); with 200 assets, 5% in both cases ([validation](../validation.md)).
- **Check with `beta_test` first that the assets move with the new factor.** For a factor of pure noise the standard error is too small by about \(\sqrt{1 + T/N}\): with T = 480 such a factor looked significant 70% of the time with 25 assets, 40% with 100 and 22% with 200.
