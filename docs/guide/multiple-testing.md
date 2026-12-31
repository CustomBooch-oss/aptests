# Multiple testing and the factor zoo

![Many signals over a threshold that only a few pass](../images/ideas/multiple-testing.svg){ .idea }

Which results survive when many things were tried? Hundreds of factors have been proposed to explain the cross-section of returns. If each candidate is tested at the 5% level, about one in twenty useless candidates looks significant by chance.

Harvey, Liu and Zhu (2016) argue that, given how many factors have been tried, a new factor needs a t-statistic above about 3, not 2, to be taken seriously.

`adjust_pvalues` turns a set of p-values into adjusted ones. Reject the hypotheses whose adjusted p-value is below your level.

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

The p-values can come from any test in the package: `beta_test` or `fama_macbeth` per factor, `sharpe_test` per strategy, `grs` per model. `tests_frame` puts test results in one table and, with `method`, adds adjusted p-values (it needs pandas):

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

- **Count every test you ran**, not just those you report. The adjustment only helps if the family is complete. Factors tried in earlier papers count too, which is the point of the t > 3 rule.
- **These methods take the p-values as given.** They do not fix a wrong p-value, such as a Fama-MacBeth t-statistic for a useless factor. Check [identification](identification.md) first.

## Many signals against a benchmark: `romano_wolf`

Which of the signals you tried have an alpha on a benchmark model? With every signal's return series, `romano_wolf` tests them together.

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

The first line lists the signals for which the test finds evidence of a positive alpha. The chance of one or more false discoveries stays near the level. `factors=None` tests the mean returns instead. `alternative="two-sided"` (the default) also finds negative alphas.

Set `lags="auto"` when what the model leaves unexplained is autocorrelated. By default each period counts as independent, and false discoveries become too frequent.

??? note "Details: false discoveries with autocorrelated residuals"
    Share of samples with one or more false discoveries at the 5% level (240 months, 10 assets, no true alphas, 1,000 samples):

    | Autocorrelation | no `lags` (default) | `lags=4` | `lags="auto"` |
    |---|---|---|---|
    | 0 | 5.7% | 6.4% | 5.7% |
    | 0.1 | 11.6% | 7.2% | 7.7% |
    | 0.2 | 20.6% | 8.4% | 7.9% |
    | 0.3 | 33.0% | 9.8% | 9.0% |

??? note "Details: how it differs from other tools"
    `romano_wolf` resamples the periods, so it uses the actual correlation between the signals. Holm's adjustment must allow for the worst case.

    `romano_wolf` asks which of many return series have an alpha. `harvey_liu` asks which factors help to price a given set of test assets.

With only the best strategy's returns and the number tried, use [`deflated_sharpe`](sharpe.md#the-best-of-many-deflated_sharpe). It compares that strategy's Sharpe ratio with the best that luck would give.

## Which funds have skill? `giglio_liao_xiu`

Which funds have a positive alpha, allowing for how many funds there are? If the model omits a priced factor, every fund that loads on it seems skilled. `giglio_liao_xiu` (Giglio, Liao and Xiu 2021) finds such hidden factors in what the returns share, removes their premia and tests the rest:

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

`giglio_liao_xiu` finds all 15 skilled funds and no others, which is lucky: a false discovery rate of 5% allows some wrong names. The BH adjustment ignores the hidden factor and gets 58 of its 70 names wrong.

`res.to_frame()` has every fund's alpha, t-statistic and p-values. `res.components` holds the hidden factors: compare them with bonds, momentum or a style index to identify them. Pass a data frame itself, not its `.values`, to keep the funds' names instead of `asset_0`, `asset_1` and so on.

!!! warning "Autocorrelated or smoothed returns"

    Use `lags=4` with monthly data when returns are autocorrelated, as for hedge funds with illiquid holdings. Smoothed returns need more settings (see the details on smoothed returns).

- **Hidden factors held by few funds** may not be found, and their premia then look like skill.
- **Skill that goes with a hidden style** cannot be separated from the style's premium if skilled funds have more exposure to it than other funds. Put an index of every style you know of into `factors` from the start.
- **The 5% is an average over samples.** One sample's share of wrong names can be far from it.

??? note "Details: size in simulations"
    With one or two hidden factors, 60 to 600 months and 50 to 1,000 funds, 3% to 5% of the names were wrong. When the hidden factors were ignored, 13% to 76% were wrong ([validation](../validation/many-assets.md)).

    With 200 funds the share of wrong names in one sample has a standard deviation of about 6 points, and with 50 about 12.

??? note "Details: autocorrelated returns"
    Hedge funds with illiquid holdings often have an autocorrelation of 0.2 or more. Share of wrong names without `lags`:

    | Autocorrelation | Wrong names |
    |---|---|
    | 0.2 | 14% |
    | 0.4 | 30% |

    With `lags=4` and monthly data 4% to 6% were wrong, from 60 months on (7% with an autocorrelation of 0.6 and 60 months). It costs almost nothing when there is no autocorrelation.

    `advise` reports the autocorrelation and then recommends the test with `lags=4`.

??? note "Details: smoothed returns"
    Some funds report averages of this month's and earlier returns, so last month's factors move this month's returns too.

    Use `lags=4`, add the factors of the last two months as further columns of `factors`, and set `n_components` one or two higher, as a hidden factor is smoothed as well.

    | Setting | Wrong names |
    |---|---|
    | 120 months or more | 5% |
    | 60 months, or funds also open and close | 7% to 8% |
    | Without the higher `n_components` | 5% to 9% |

??? note "Details: the hidden factors"
    **Number.** The number of hidden factors is that of the components that stand out. Set `n_components` one higher and compare: one too many costs little, one too few brings the problem back.

    **Volatility.** Unlike the published method, aptests gives less weight to more volatile funds and turbulent months when looking for hidden factors.

    **Few holders.** A hidden factor that few funds hold, or a weak one held by a fifth of them, may not be found. Its premium then looks like skill: in simulations of a style held by 5% to 20% of the funds, 9% to 23% of the names were wrong. If the names on the list share a style, see the next box.

??? note "Details: skill that goes with a style"
    If the skilled funds also hold more of a hidden factor than the others do, no test can tell their skill from its premium. Simulations with 10% to 30% skilled funds:

    | Style | Wrong names | Skilled funds found |
    |---|---|---|
    | Hidden | 8% to 21% | as few as 46% |
    | Among `factors` | 4% to 5% | over 95% |

    Add the styles to `factors` before seeing the list. Choosing factors by the names they remove is another look at the same data.

??? note "Details: options"
    `small_sample=False` gives the test as published. It is meant for long samples: with 60 months 9% to 10% of the names were wrong in simulations ([differences](../validation.md#where-aptests-departs-from-the-published-method)).

    Set `traded=False` if some of `factors` are not returns.

To limit the chance of even one wrong name instead of their share, use `romano_wolf(..., alternative="greater")`, with a model that leaves nothing out, and `lags="auto"` if the returns are autocorrelated.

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

Which of many candidate factors help to price your test assets? `harvey_liu` (Harvey and Liu 2021) selects factors one at a time and adjusts for the number of candidates tried.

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

`res.to_frame()` tabulates the result. Options:

- `baseline` keeps some factors in the model from the start: only the others are candidates.
- `method="median"` uses medians of the scaled intercepts, which Harvey and Liu prefer with individual stocks. `market_values` (periods by assets) weights the assets by size.
- `unbalanced=True` takes stocks that enter and leave the sample. `lags` allows for autocorrelated returns.

!!! warning

    The test can select a useless candidate too often when the candidate's mean is far from 0. Be wary of a selected factor with a large mean and little else to recommend it.

??? note "Details: how factors are selected"
    Each test asset's time-series intercept measures what the model leaves unexplained. A candidate is judged by the statistic SI: how much adding it shrinks the intercepts, scaled by their standard errors. SI is negative when the candidate helps.

    To ask whether the best candidate's SI could be luck, each candidate is replaced by its part that the factors already selected explain (its regression on them minus the intercept). That part by construction adds nothing in the sample.

    The periods are then resampled. The minimum SI over all candidates in each resample gives the distribution of the best result luck alone produces.

??? note "Details: unbalanced panels and lags"
    With `unbalanced=True` the pseudo-factor is the same for all assets, as in the authors' code.

    `lags` resamples blocks of `lags + 1` periods, the robustness check of Harvey and Liu for autocorrelated returns.

??? note "Details: size with useless candidates"
    In the validation design, at the 5% level:

    | Useless candidates | Samples with at least one selected |
    |---|---|
    | Mean 0 | 2.7% |
    | Means of 0.5% a month | 20.5% |

    The null replaces each candidate by its demeaned part. That leaves out the spread that a candidate's mean, times the noise in each asset's loading on it, adds to the intercepts.

## A new factor against the zoo: `feng_giglio_xiu`

Does a new factor add to hundreds of existing ones? `feng_giglio_xiu` (Feng, Giglio and Xiu 2020) tests the new factor's SDF loading, not its risk premium. A factor can earn a premium only because it is correlated with factors already in the SDF.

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

The loading gets a standard t-test. `selection_frequency` shows how often each control was selected across random splits. Compare `params` with `params_single`, which selects controls only for how well they explain mean returns and can give a biased estimate.

!!! warning

    **Check with `beta_test` first that the assets move with the new factor.** If they do not, its loading is not identified, and a result that is not significant says nothing.

??? note "Details: double selection"
    With many controls, the regression of mean returns on all covariances is infeasible or noisy. Choosing controls by LASSO alone leaves out some that matter and biases the estimate.

    Double selection keeps the controls that explain mean returns and those whose exposures move with the new factor's. It then estimates the loading by OLS on those.

??? note "Details: penalties and splits"
    Cross-validation over random folds of periods chooses the penalties. Different random splits choose different penalties, so Feng, Giglio and Xiu average over 200 splits. `repeats` (20 by default) does the same. With 20 splits the verdict can still change with `rng`: on the authors' data it did so for 3 of 15 factors. For results that matter, use `repeats=200`, as the paper does, and compare two values of `rng`.

    `penalty` fixes the three penalties instead, to check how much the conclusion depends on them. With several new factors, the second and third in `res.penalties` are averages over the factors, so passing them back can select other controls.

??? note "Details: size in simulations"
    In the simulation design of Feng, Giglio and Xiu, rejections of a true loading at the 5% level:

    | Version | Setting | Rejections |
    |---|---|---|
    | aptests | also with as many controls as test assets (100 of each) | 2% to 4% |
    | Published | 50 controls and 200 assets | 5% to 7% |
    | Published | 100 of each | up to 14% |

    The aptests standard error adds the noise of the assets' own returns, which the published one leaves out. With 25 assets and 5 controls, rejections of a true loading of zero at the 5% level were ([validation](../validation/selection.md)):

    | Version | Rejections |
    |---|---|
    | aptests | 4% to 5% |
    | Published (`small_sample=False`) | 7% to 20% |

    With the published version, a factor that the assets do not move with looked significant 70% of the time with 25 assets and T = 480.
