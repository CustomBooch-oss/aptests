# aptests { .in-picture }

![aptests: Asset-pricing tests in Python](images/header-light.svg#only-light)
![aptests: Asset-pricing tests in Python](images/header-dark.svg#only-dark)

**Asset-pricing tests in Python.** Give it the excess returns of test assets and factors, one row per period. The [validation page](validation.md) shows how often the tests reject a true null in simulated samples of many sizes and kinds, so you can see which suit data like yours.

**New here?** Start with [From returns to an answer](how-to/start-to-finish.md): a whole analysis on real data, step by step, with each result explained. It also runs [in the browser](https://colab.research.google.com/github/CustomBooch-oss/aptests/blob/main/notebooks/start-to-finish.ipynb), with nothing to install.

<div class="grid cards" markdown>

-   ![One asset far above the line that the model draws through the others](images/ideas/alpha.svg){ .idea }

    **Is my factor model adequate for these assets?**

    [`evaluate`](getting-started.md) for every standard check at once, or [`grs`](guide/alpha-tests.md), [`fama_macbeth`](guide/fama-macbeth.md)

-   ![Many signals over a threshold that only a few pass](images/ideas/multiple-testing.svg){ .idea }

    **Does my signal have an alpha, after all the ones I tried?**

    [`alphas`](guide/alpha-tests.md), [`romano_wolf`](guide/multiple-testing.md#many-signals-against-a-benchmark-romano_wolf), [`deflated_sharpe`](guide/sharpe.md#the-best-of-many-deflated_sharpe)

-   ![Portfolios sorted on a characteristic, with rising mean returns](images/ideas/portfolio-sorts.svg){ .idea }

    **Does a stock characteristic predict returns?**

    [`sort_portfolios`, `monotonicity_test`, `characteristic_premia`](guide/sorts.md)

-   ![Two models on a balance](images/ideas/model-comparison.svg){ .idea }

    **Which model is better?**

    [`compare_models`, `rsquared_test`, `out_of_sample`](guide/model-comparison.md)

-   ![The distribution of a test statistic, with its tail shaded](images/ideas/size-of-a-test.svg){ .idea }

    **Can the data tell at all?**

    [`beta_test`, `rank_test`](guide/identification.md), [`grs_power`](guide/alpha-tests.md#is-the-sample-long-enough-grs_power)

-   ![A table of data with one bad cell marked](images/ideas/data-check.svg){ .idea }

    **Are my files right?**

    [From raw files to a checked result](from-raw-files.md), with a check after each step

</div>

[Which test do I need?](choosing-a-test.md) covers every test.

```bash
pip install aptests
```

```python
import numpy as np
import aptests as apt

rng = np.random.default_rng(0)
factors = 0.005 + 0.04 * rng.standard_normal((240, 3))  # 240 months, 3 factors
portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((240, 10))

result = apt.grs(portfolios, factors)
print(result.statistic, result.pvalue)
```

For the package itself, read [Getting started](getting-started.md), then [From raw files to a checked result](from-raw-files.md) and [Which test do I need?](choosing-a-test.md). Testing a factor of your own? Follow the [tutorial](tutorial-new-factor.md).

Short answers with code to copy: [GRS test in Python](how-to/grs-test-python.md), [Fama-MacBeth regression in Python](how-to/fama-macbeth-python.md), [is my factor useless?](how-to/useless-factor.md), [comparing two Sharpe ratios](how-to/sharpe-ratio-test-python.md) and [coming from R or Stata](coming-from-r-or-stata.md).

## Why use it

![How often seven tests reject a true null at the 5% level with 25 assets, one factor and 120 months: 25% to 71% of the time with textbook p-values, 2% to 7% with the defaults of aptests](images/short-samples.svg){ .chart }

Simulated data, 25 assets, one factor, 120 months, tests at the 5% level. With more assets or factors, or months as turbulent as real ones, some tests still reject too often: [the full table](validation/many-assets.md#published-tests-and-the-defaults).

- **Checked against outside implementations** (the R packages spantest, sandwich, plm and PeerPerformance; statsmodels; linearmodels; replication code by other researchers) and published examples, and by size simulations and the jackknife. See [How it is validated](validation.md).
- **Honest standard errors.** `fama_macbeth` reports the classic, Shanken, robust and misspecification-robust errors side by side, so you can see when a conclusion depends on assuming the model is right.
- **Light.** It depends only on NumPy and SciPy, and accepts NumPy arrays, pandas and Polars.

## Citing

DOI [10.5281/zenodo.24988722](https://doi.org/10.5281/zenodo.24988722). GitHub's "Cite this repository" button gives the full reference.
