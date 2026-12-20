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

Two caveats:

- **Count every test you ran**, not just those you report. The adjustment only helps if the family is complete. Factors tried in earlier papers count too, which is the point of the t > 3 rule.
- **These methods take the p-values as given.** They do not fix a p-value that is wrong to begin with, such as a Fama-MacBeth t-statistic for a useless factor. Check [identification](identification.md) first.
