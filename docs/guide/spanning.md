# Mean-variance spanning

A set of benchmark assets **spans** a set of test assets if adding the test assets does not improve the mean-variance frontier. Regress the test assets on the benchmarks,

\[ R_{2t} = \alpha + \beta' R_{1t} + \varepsilon_t, \]

and define \(\delta = \mathbf 1_N - \beta' \mathbf 1_K\). Spanning means \(\alpha = 0\) **and** \(\delta = 0\) (Huberman and Kandel 1987):

- \(\alpha = 0\): the test assets add nothing to the **tangency** portfolio for a riskless rate of zero (the means are spanned);
- \(\delta = 0\): the test assets add nothing to the **global minimum-variance** portfolio.

Use returns, not excess returns, when the frontier itself is the question (for example, does adding emerging markets help a developed-markets investor?).

## Joint test: `huberman_kandel`

```python
import numpy as np
import aptests as apt

rng = np.random.default_rng(2)
T = 300
benchmarks = 0.006 + 0.045 * rng.standard_normal((T, 3))
b = rng.uniform(-0.5, 1.5, (2, 4))
beta = np.vstack([b, 1 - b.sum(axis=0)])  # columns sum to 1, so delta = 0
spanned = benchmarks @ beta + 0.02 * rng.standard_normal((T, 4))  # and alpha = 0

print(apt.huberman_kandel(spanned, benchmarks).pvalue)  # not rejected: spanned
```

These F tests are exact for normal i.i.d. residuals. With fat tails or conditional heteroskedasticity, use `huberman_kandel(test_assets, benchmarks, robust=True)`: the GMM Wald test of Kan and Zhou (2012), with Newey-West `lags` if the returns are autocorrelated. Its p-value is from the [fixed-b distribution](fama-macbeth.md#choosing-the-lags); `fixed_b=False` gives the paper's chi-square with 2N degrees of freedom, which rejects too often with many assets. The default p-value also rejects too often when there are many assets for the months: at the 5% level 29% of true nulls with 25 assets and 120 months, 16% with 240 months, 8.5% with 600 months or with five assets and 120 months. Use the F test there, or fewer assets. For one test asset the statistic equals statsmodels' HC0 (or HAC) Wald test of the same two restrictions.

## Which part fails: `step_down`

The joint test does not say *why* spanning fails. Kan and Zhou (2012) split it into two independent F tests:

```python
f1, f2 = apt.step_down(spanned + 0.004, benchmarks)  # add alpha only
print(f1.pvalue)  # small: the means are not spanned
print(f2.pvalue)  # large: the minimum-variance portfolio is still spanned
```

- `F1` tests \(\alpha = 0\) (equal to GRS).
- `F2` tests \(\delta = 0\) given \(\alpha = 0\).

Because the two are independent under the joint null, testing each at level \(a\) gives an overall size of \(1 - (1-a)^2\).

!!! note "Power"
    Kan and Zhou show that the joint test mostly detects differences in the minimum-variance portfolio and has little power against differences in the tangency portfolio. The step-down test separates the two.

## Minimum variance only: `kempf_memmel`

`kempf_memmel` tests \(\delta = 0\) without assuming \(\alpha = 0\): do the test assets change the global minimum-variance portfolio? This matters to investors who only minimise risk. It equals the F test on the minimum-variance weights from Kempf and Memmel's (2006) single regression.

## Requirements

All of these are exact F tests under i.i.d. normal residuals and need \(T - K - N \ge 1\) (\(\ge 0\) for `kan_zhou_f2`).
