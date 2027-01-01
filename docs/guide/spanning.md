# Mean-variance spanning

Benchmarks **span** test assets if adding these does not improve the mean-variance frontier. Regress test assets on benchmarks,

\[ R_{2t} = \alpha + \beta' R_{1t} + \varepsilon_t, \]

and define \(\delta = \mathbf 1_N - \beta' \mathbf 1_K\). Spanning means \(\alpha = 0\) **and** \(\delta = 0\) (Huberman and Kandel 1987):

- \(\alpha = 0\): nothing added to the **tangency** portfolio for a zero riskless rate (means spanned);
- \(\delta = 0\): nothing added to the **global minimum-variance** portfolio.

Give returns in decimals that include the risk-free rate (0.01, not 1.01), not excess returns.

??? note "Details: an example question"
    Does adding emerging markets help a developed-markets investor?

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

The default F test assumes normal i.i.d. residuals. With fat tails or conditional heteroskedasticity, use `huberman_kandel(test_assets, benchmarks, robust=True)`. Add Newey-West `lags` if the returns are autocorrelated.

!!! warning "Robust test with many assets"
    The robust p-value is not reliable when there are many assets for the months: it rejects too often or, close to its limit of \(T > 2N + K\), hardly ever. Use the F test there, or fewer assets.

??? note "Details: the robust test and its size"
    This is the GMM Wald test of Kan and Zhou (2012). Its p-value is from the [fixed-b distribution](fama-macbeth.md#choosing-the-lags). `fixed_b=False` gives Kan and Zhou's chi-square with 2N degrees of freedom, which rejects too often with many assets.

    With the default p-value, rejections of true nulls at the 5% level were:

    | Assets | Months | Rejections |
    | :--- | :--- | :--- |
    | 25 | 120 | 23% |
    | 25 | 240 | 14% |
    | 25 | 600 | 7.9% |
    | 5 | 120 | 7.5% |

    These are for three benchmarks. With six benchmarks, 25 assets and 60 months, just above the limit, it rejected 0.3% of true nulls, and 44% of false ones that the F test always rejected ([table](../validation/many-assets.md#several-factors)).

    For one test asset the statistic equals statsmodels' HC0 (or HAC) Wald test of the same two restrictions.

## Which part fails: `step_down`

`step_down` shows *why* spanning fails, with two independent F tests (Kan and Zhou 2012):

```python
f1, f2 = apt.step_down(spanned + 0.004, benchmarks)  # add alpha only
print(f1.pvalue)  # small: the means are not spanned
print(f2.pvalue)  # large: the minimum-variance portfolio is still spanned
```

- `F1` tests \(\alpha = 0\) (equal to GRS).
- `F2` tests \(\delta = 0\) given \(\alpha = 0\).

`F1` asks about the tangency portfolio for a riskless rate of zero. So `F1` and `F2` depend on the level of the returns: adding the same constant to all of them changes the results. The joint test and `kempf_memmel` do not.

??? note "Details: power and overall size"
    The joint test mostly detects differences in the minimum-variance portfolio and has little power against differences in the tangency portfolio (Kan and Zhou). The step-down test separates the two.

    The two tests are independent under the joint null. Testing each at level \(a\) therefore gives an overall size of \(1 - (1-a)^2\).

## Minimum variance only: `kempf_memmel`

For risk minimisers, `kempf_memmel` tests \(\delta = 0\) without assuming \(\alpha = 0\).

??? note "Details: the regression behind it"
    The test equals the F test on the minimum-variance weights from Kempf and Memmel's (2006) single regression.

## Requirements

The exact F tests on this page assume i.i.d. normal residuals. They need \(T - K - N \ge 1\) (\(\ge 0\) for `kan_zhou_f2`).
