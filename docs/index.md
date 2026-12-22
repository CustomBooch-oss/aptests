# aptests

**Asset-pricing tests in Python.** Given factor returns and test-asset returns, aptests answers the standard questions about a factor model:

- **Are my data ready?** `read_returns`, `align`, `check_data`
- **Do the factors price the assets?** `grs`, `pesaran_yamagata`, `bayes_alpha_test`
- **Do some assets add anything to others?** `huberman_kandel`, `step_down`, `kempf_memmel`
- **What are the risk premia, and are they significant?** `fama_macbeth`, with four kinds of standard error
- **Are the premia identified, or is a factor useless?** `beta_test`, `rank_test`, `premia_test`
- **How badly does a stochastic discount factor misprice the assets?** `hj_distance`, `sdf_gmm`
- **Is one Sharpe ratio really higher than another?** `sharpe_ratio`, `sharpe_test`
- **Which of many tested factors survive?** `adjust_pvalues`
- **How do several models compare?** `compare_models`
- **All of the standard checks at once?** `evaluate`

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

New here? Start with [Getting started](getting-started.md), then [From raw files to a checked result](from-raw-files.md) and [Which test do I need?](choosing-a-test.md). Testing a factor of your own? Follow the [tutorial](tutorial-new-factor.md).

## Why use it

- **Checked against outside implementations** (the R packages spantest, sandwich, plm and PeerPerformance; statsmodels; linearmodels; replication code by other researchers) and published examples, and by size simulations and the jackknife. See [How it is validated](validation.md).
- **Honest standard errors.** `fama_macbeth` reports the classic, Shanken, robust and misspecification-robust errors side by side, so you can see when a conclusion depends on assuming the model is right.
- **Small.** It depends only on NumPy and SciPy, and accepts NumPy arrays, pandas and Polars.

## Citing

DOI [10.5281/zenodo.24988722](https://doi.org/10.5281/zenodo.24988722). GitHub's "Cite this repository" button gives the full reference.
